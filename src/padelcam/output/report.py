"""The match report: one HTML page (and the same numbers as JSON) a player
or coach can open without any tool. The rallies, how much of the time the
ball was in play, the shots, and per player: shots, rallies, distance
covered in play, how far from the net they played, and a heatmap of where
they stood.

The heatmap shows a player's own half: the pairs change ends during a
match, so a rally a player spent on the far half is turned round the
court's centre onto the near one. Each map is then seen from behind the
player, net at the top, their left on the left.

Distance is summed over the rallies only, from the feet positions
smoothed over a few frames; a step faster than a sprint is a tracking
jump, not running, and is left out.
"""

from __future__ import annotations

import base64
import html
import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from padelcam.geometry import court
from padelcam.output import overlay
from padelcam.output.recording import Rally, Recording

PLAYERS = ("P1", "P2", "P3", "P4")
SMOOTH = 5  # positions are smoothed over this many processed frames
MAX_MPS = 9.0  # faster steps are tracking jumps
AT_NET_M = 4.0  # within this of the net a player is at the net
CELL_M = 0.25  # heatmap cells
BLUR_M = 0.6  # and how far each position is spread
MAP_PX_PER_M = 14  # heatmap picture scale
LONGEST = 5  # rallies listed as the longest


@dataclass
class PlayerStats:
    """One player's numbers over the stretch."""

    player: str
    shots: int
    shot_share: float  # of all shots in rallies
    rallies: int  # rallies with at least one of their shots
    distance_m: float  # covered while the ball was in play
    from_net_m: float  # mean distance from the net in play
    at_net: float  # share of in-play time within AT_NET_M of the net


def _clock(t: float) -> str:
    m, s = divmod(round(t), 60)
    return f"{m}:{s:02d}"


def _in_play(b: Recording, t: float) -> Rally | None:
    return next((r for r in b.rallies if r.start <= t <= r.end), None)


def _tracks(b: Recording) -> dict[str, list[tuple[float, float, float, int]]]:
    """Per player: (t, x, y, rally) of every processed frame in play, the
    position smoothed with a running median."""
    vfps = b.fps * b.step
    raw: dict[str, list[tuple[float, float, float, int]]] = {p: [] for p in PLAYERS}
    for frame in sorted(b.positions):
        t = frame / vfps
        r = _in_play(b, t)
        if r is None:
            continue
        for name, p in b.positions[frame].items():
            if name in raw:
                raw[name].append((t, p.xy_m[0], p.xy_m[1], r.number))
    out: dict[str, list] = {}
    for name, rows in raw.items():
        if not rows:
            out[name] = []
            continue
        a = np.array(rows)
        sm = a.copy()
        h = SMOOTH // 2
        for i in range(len(a)):
            same = a[max(0, i - h) : i + h + 1]
            same = same[same[:, 3] == a[i, 3]]
            sm[i, 1:3] = np.median(same[:, 1:3], axis=0)
        out[name] = [tuple(r) for r in sm]
    return out


def _distance(rows) -> float:
    """Metres walked along `rows`, steps within one rally only."""
    total = 0.0
    for (t0, x0, y0, r0), (t1, x1, y1, r1) in pairwise(rows):
        if r0 != r1 or t1 <= t0:
            continue
        d = float(np.hypot(x1 - x0, y1 - y0))
        if d / (t1 - t0) <= MAX_MPS:
            total += d
    return total


def player_stats(b: Recording) -> list[PlayerStats]:
    tracks = _tracks(b)
    shots_all = len(b.hits)
    out = []
    for name in PLAYERS:
        mine = [h for h in b.hits if h.player == name]
        rows = tracks[name]
        ys = np.array([r[2] for r in rows]) if rows else np.zeros(0)
        from_net = np.abs(ys - court.NET_Y)
        out.append(
            PlayerStats(
                player=name,
                shots=len(mine),
                shot_share=round(len(mine) / shots_all, 3) if shots_all else 0.0,
                rallies=len({h.rally for h in mine}),
                distance_m=round(_distance(rows), 1),
                from_net_m=round(float(from_net.mean()), 2) if len(rows) else 0.0,
                at_net=round(float((from_net < AT_NET_M).mean()), 3)
                if len(rows)
                else 0.0,
            )
        )
    return out


def own_half(rows):
    """`rows` (t, x, y, rally) with every rally the player spent mostly on
    the far half turned round the court's centre onto the near half."""
    far = {}
    for _, _, y, r in rows:
        far.setdefault(r, []).append(y < court.NET_Y)
    turn = {r: np.mean(f) > 0.5 for r, f in far.items()}
    return [
        (t, court.WIDTH_M - x, court.LENGTH_M - y, r) if turn[r] else (t, x, y, r)
        for t, x, y, r in rows
    ]


def heatmap(rows, colour) -> np.ndarray:
    """The near half from above (BGR), net at the top, with where a player
    stood in play (`own_half` rows), from the court's own blue (never) up
    to the player's colour (most). Moments on the other half are left out."""
    nx = round(court.WIDTH_M / CELL_M)
    ny = round((court.LENGTH_M - court.NET_Y) / CELL_M)
    counts = np.zeros((ny, nx), np.float32)
    for _, x, y, _ in rows:
        i, j = int((y - court.NET_Y) / CELL_M), int(x / CELL_M)
        if y >= court.NET_Y and 0 <= i < ny and 0 <= j < nx:
            counts[i, j] += 1
    grid: np.ndarray = cv2.GaussianBlur(counts, (0, 0), BLUR_M / CELL_M)
    if grid.max() > 0:
        grid /= grid.max()
    s, m = MAP_PX_PER_M, 10
    w, h = round(court.WIDTH_M * s), round((court.LENGTH_M - court.NET_Y) * s)
    dens = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1) ** 0.8
    base = np.array((92, 52, 20), np.float32)  # dark court blue
    top = np.array(colour, np.float32)
    img = np.full((h + 2 * m, w + 2 * m, 3), (26, 22, 20), np.uint8)
    img[m : m + h, m : m + w] = (base + (top - base) * dens[..., None]).astype(np.uint8)
    for a, b2 in court.LINES.values():
        ya, yb = max(a[1], court.NET_Y), max(b2[1], court.NET_Y)
        if ya == yb == court.NET_Y and a[1] < court.NET_Y:
            continue  # all on the far half
        pa = (round(m + a[0] * s), round(m + (ya - court.NET_Y) * s))
        pb = (round(m + b2[0] * s), round(m + (yb - court.NET_Y) * s))
        cv2.line(img, pa, pb, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def _png(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def summary(b: Recording, players: list[PlayerStats]) -> dict:
    """The report's numbers, as written to report.json."""
    length = b.end - b.start
    in_play = sum(r.duration for r in b.rallies)
    longest = sorted(b.rallies, key=lambda r: (-len(r.hits), -r.duration))[:LONGEST]
    return {
        "booking": b.name,
        "video": b.video.name,
        "stretch": {"start_s": round(b.start, 2), "end_s": round(b.end, 2)},
        "rallies": len(b.rallies),
        "in_play_s": round(in_play, 1),
        "in_play_share": round(in_play / length, 3) if length else 0.0,
        "shots": len(b.hits),
        "shots_per_rally": round(len(b.hits) / len(b.rallies), 2) if b.rallies else 0.0,
        "players": [asdict(p) for p in players],
        "rally_list": [
            {
                "rally": r.number,
                "start_s": round(r.start, 2),
                "duration_s": round(r.duration, 2),
                "shots": len(r.hits),
                "end_by": r.end_by,
                "hitters": [h.player for h in r.hits],
            }
            for r in b.rallies
        ],
        "longest": [r.number for r in longest],
    }


CSS = """
:root { color-scheme: dark; --surface: #14161a; --raised: #1d2026; --line: #2c3038;
  --text: #eceef1; --text-2: #a3a8b1; --bar: #5b9df0; --bar-top: #8fbcf7; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text);
  font: 15px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 40px 0 12px; }
.sub { color: var(--text-2); margin: 0; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 24px; }
.tile { background: var(--raised); border-radius: 10px; padding: 14px 16px; }
.tile b { display: block; font-size: 30px; font-weight: 700; }
.tile span { color: var(--text-2); font-size: 13px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 8px 10px; border-bottom: 1px solid var(--line); }
th { color: var(--text-2); font-weight: 500; font-size: 13px; }
th:first-child, td:first-child { text-align: left; }
td.l, th.l { text-align: left; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  margin-right: 8px; vertical-align: 0; }
.maps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.maps figure { margin: 0; background: var(--raised); border-radius: 10px; padding: 10px;
  text-align: center; }
.maps img { width: 100%; height: auto; display: block; border-radius: 6px; }
.maps figcaption { margin-top: 8px; color: var(--text-2); font-size: 13px; }
.maps figcaption b { color: var(--text); }
.chart { background: var(--raised); border-radius: 10px; padding: 16px 12px 8px; }
.chart svg { width: 100%; height: auto; display: block; }
.chart .bar { fill: var(--bar); } .chart .bar.top { fill: var(--bar-top); }
.chart g.m:hover .bar { fill: #ffffff; }
.chart text { fill: var(--text-2); font-size: 11px; }
.chart .grid { stroke: var(--line); stroke-width: 1; }
.tip { position: fixed; pointer-events: none; background: #000c; color: #fff;
  padding: 6px 9px; border-radius: 6px; font-size: 13px; display: none; }
details { margin-top: 10px; } summary { cursor: pointer; color: var(--text-2); }
.seq { color: var(--text-2); font-size: 13px; }
.note { color: var(--text-2); font-size: 13px; margin-top: 40px; }
@media (max-width: 760px) { .tiles, .maps { grid-template-columns: repeat(2, 1fr); } }
"""

TIP_JS = """
const tip = document.querySelector('.tip');
document.querySelectorAll('g.m').forEach(g => {
  g.addEventListener('mousemove', e => { tip.textContent = g.dataset.tip;
    tip.style.display = 'block'; tip.style.left = (e.clientX + 12) + 'px';
    tip.style.top = (e.clientY - 30) + 'px'; });
  g.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
});
"""


def _chart(b: Recording, top: set[int]) -> str:
    """Shots per rally in the order played, as an SVG bar chart; the
    longest rallies in a lighter blue with their number over them."""
    n = len(b.rallies)
    if not n:
        return "<p class='sub'>No rallies found.</p>"
    W, H, left, bottom, topm = 960, 220, 34, 26, 16
    most = max(len(r.hits) for r in b.rallies)
    ymax = max(2, most + (most % 2))
    slot = (W - left - 8) / n
    bw = max(4.0, min(28.0, slot - 2))

    def y(v: float) -> float:
        return H - bottom - (H - bottom - topm) * v / ymax

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Shots per rally">']
    for v in range(0, ymax + 1, max(1, ymax // 4)):
        parts.append(
            f'<line class="grid" x1="{left}" x2="{W - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
        )
        parts.append(
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>'
        )
    for i, r in enumerate(b.rallies):
        x = left + i * slot + (slot - bw) / 2
        k = len(r.hits)
        h = max(0.0, y(0) - y(k))
        tip = f"Rally {r.number} at {_clock(r.start)}: {k} shots, {r.duration:.1f} s"
        cls = "bar top" if r.number in top else "bar"
        parts.append(
            f'<g class="m" data-tip="{html.escape(tip)}">'
            f'<rect x="{x - 2:.1f}" y="{topm}" width="{bw + 4:.1f}" height="{y(0) - topm:.1f}" fill="transparent"/>'
            f'<path class="{cls}" d="M{x:.1f},{y(0):.1f} V{y(0) - h + min(4, h):.1f} '
            f"q0,-{min(4, h):.1f} {min(4, bw / 2):.1f},-{min(4, h):.1f} H{x + bw - min(4, bw / 2):.1f} "
            f'q{min(4, bw / 2):.1f},0 {min(4, bw / 2):.1f},{min(4, h):.1f} V{y(0):.1f} Z"/></g>'
        )
        if r.number in top:
            parts.append(
                f'<text x="{x + bw / 2:.1f}" y="{y(k) - 5:.1f}" text-anchor="middle">{k}</text>'
            )
        if n <= 40 or i % 5 == 0:
            parts.append(
                f'<text x="{x + bw / 2:.1f}" y="{H - 8}" text-anchor="middle">{r.number}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def html_page(
    b: Recording, data: dict, players: list[PlayerStats], maps: dict[str, str]
) -> str:
    e = html.escape
    tiles = [
        (data["rallies"], "rallies"),
        (
            f"{data['in_play_share'] * 100:.0f}%",
            f"ball in play ({_clock(data['in_play_s'])} of {_clock(b.end - b.start)})",
        ),
        (data["shots"], f"shots, {data['shots_per_rally']:.1f} per rally"),
        (
            max((len(r.hits) for r in b.rallies), default=0),
            "shots in the longest rally",
        ),
    ]
    rows = []
    for p in players:
        c = overlay.hex_colour(overlay.PLAYER[p.player])
        rows.append(
            f"<tr><td><span class='dot' style='background:{c}'></span>{p.player}</td>"
            f"<td>{p.shots}</td><td>{p.shot_share * 100:.0f}%</td><td>{p.rallies}</td>"
            f"<td>{p.distance_m:.0f} m</td><td>{p.from_net_m:.1f} m</td>"
            f"<td>{p.at_net * 100:.0f}%</td></tr>"
        )
    by_number = {r.number: r for r in b.rallies}
    longest = []
    for num in data["longest"]:
        r = by_number[num]
        seq = " → ".join(h.player for h in r.hits)
        longest.append(
            f"<tr><td>Rally {r.number}</td><td>{_clock(r.start)}</td><td>{len(r.hits)}</td>"
            f"<td>{r.duration:.1f} s</td><td class='l'>{e(r.end_by)}</td>"
            f"<td class='l seq'>{e(seq)}</td></tr>"
        )
    all_rows = "".join(
        f"<tr><td>{r.number}</td><td>{_clock(r.start)}</td><td>{len(r.hits)}</td>"
        f"<td>{r.duration:.1f} s</td><td class='l'>{e(r.end_by)}</td></tr>"
        for r in b.rallies
    )
    figs = "".join(
        f"<figure><img src='{maps[p.player]}' alt='Where {p.player} stood in play'>"
        f"<figcaption><span class='dot' style='background:"
        f"{overlay.hex_colour(overlay.PLAYER[p.player])}'></span><b>{p.player}</b> · "
        f"{p.from_net_m:.1f} m from the net</figcaption></figure>"
        for p in players
    )
    stretch = f"{_clock(b.start)}–{_clock(b.end)}"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Match report · {e(b.name)}</title><style>{CSS}</style></head>
<body><main>
<h1>Match report</h1>
<p class="sub">{e(b.video.name)}, {stretch} · made by padelcam from the video alone</p>
<div class="tiles">{"".join(f"<div class='tile'><b>{v}</b><span>{e(str(t))}</span></div>" for v, t in tiles)}</div>

<h2>Players</h2>
<table><thead><tr><th>Player</th><th>Shots</th><th>Share</th><th>Rallies hit in</th>
<th>Distance in play</th><th>Mean from net</th><th>At the net</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>

<h2>Where they played</h2>
<div class="maps">{figs}</div>
<p class="sub" style="margin-top:8px">Each player on their own half, seen from behind
them with the net at the top, across the change of ends; the brighter, the more of the time
in play a player stood there.</p>

<h2>Shots per rally</h2>
<div class="chart">{_chart(b, set(data["longest"]))}</div>
<details><summary>All rallies as a table</summary>
<table><thead><tr><th>Rally</th><th>At</th><th>Shots</th><th>Length</th><th class="l">Ended by</th>
</tr></thead><tbody>{all_rows}</tbody></table></details>

<h2>Longest rallies</h2>
<table><thead><tr><th>Rally</th><th>At</th><th>Shots</th><th>Length</th><th class="l">Ended by</th>
<th class="l">Who hit</th></tr></thead><tbody>{"".join(longest)}</tbody></table>

<p class="note">Times are of the recording. A rally runs from its first shot until the ball
stops at the net or about a second after the last shot. Distance counts only the time the
ball was in play. At the net means within {AT_NET_M:.0f} m of it. Shots are counted from
the picture and the sound of the hit; the brief lists how well this works.</p>
</main><div class="tip"></div><script>{TIP_JS}</script></body></html>
"""


def write(b: Recording, out_dir: Path) -> dict:
    """report.html and report.json in out_dir; the numbers."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    players = player_stats(b)
    data = summary(b, players)
    tracks = _tracks(b)
    maps = {p: _png(heatmap(own_half(tracks[p]), overlay.PLAYER[p])) for p in PLAYERS}
    (out_dir / "report.json").write_text(json.dumps(data, indent=1) + "\n")
    (out_dir / "report.html").write_text(html_page(b, data, players, maps))
    return data
