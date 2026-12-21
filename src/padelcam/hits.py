"""Hits: which breaks in the ball's path are a racket meeting the ball.

Every event of padelcam.ball.events (and every hit inferred where the
ball came back from a player it was not seen at) gets a hitter and a
feature vector; gradient-boosted trees give each event its log-odds of
being a hit; `best_chain` then picks the hits under the rules of the
game.

The hitter is the player whose box (widened by half its height) holds
the ball; if several do, the one with the smallest box, the furthest
from the camera: the near players' tall boxes cover much of the far
court in the image, while a ball inside a far player's small box is
almost always at that player. Where players of both halves are at the
ball, the pose decides: the one whose wrist is nearest it.

Features are scale-free, so that near and far players, and cameras at
other heights, look alike: speeds in box heights per second, positions
relative to the box, directions as shares. A pre-serve bounce is a ball
dropped straight down and caught on the way up (vertical both ways); the
serve that follows sends it sideways or at an angle. The pose model's
wrists say whether a hand is at the ball and whether the arm swings; the
player positions say whether the four stand as for a serve (the server
behind their service line, the partner at the net, the receivers deep).
Where the track starts or ends there is a velocity on one side only; the
features of the other side are zero and a flag says so.

The chain (`best_chain`): hits are at least MIN_GAP_S apart; a pause of RALLY_GAP_S
without a hit ends the rally. Within a rally the pairs take turns (the
ball crosses the net between them); a pair twice in a row is allowed at
a price, as the hitter's half is sometimes misread. Opening a rally has
a price too, lower when the players stand as for a serve: balls knocked
about between points come one or two at a time, rallies come in chains.
Each event is worth its log-odds minus a bias; the chain with the
largest total wins.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from padelcam import pose, trees
from padelcam.ball.events import GAP, START, Event
from padelcam.ball.track import BallPoint
from padelcam.court import NET_Y
from padelcam.pose import SHOULDERS, WRISTS
from padelcam.serves import MATE_DEPTH_M, RECEIVER_DEPTH_M, SERVER_DEPTH_M
from padelcam.video import frames_at

REACH = 0.5  # box heights around a box that still count as at the player
MIN_GAP_S = 0.4
RALLY_GAP_S = 2.5
DRIBBLE_S = 1.2  # a pre-serve bounce this long before
VERTICAL = 0.3  # |vx| / |v| at most, for a vertical bounce
SLOPE_S = 0.25  # window for approach / recede rates
FORMATION_S = 0.6
SWING_S = 0.1  # the pose is read this long before and after the event too
STEPS = (-1, 0, 1)
KEY_CONF = 0.3
BACK_S = 1.0  # how far back a ball that reappears is followed
BACK_POINTS = 6  # seen points after it reappears, for the arc
HOLE_S = 0.5  # a player's box missing this long is filled in (see fill_holes)
EDGE_X = 0.02  # frame widths from a side edge: a box there runs out of the picture
EDGE_HOLD_S = 10.0  # a player out of the picture at a side is held this long
EDGE_W = 0.4  # width of the box put outside the edge, box heights
# a hidden hit sends the ball away: not a bounce, a catch or a lob (see unseen)
AWAY_H = 0.14  # frame heights the ball flies from the hit in the BACK_S after it
EDGE_H = 0.075  # frame heights from the border where the ball leaves the picture
CROWD = 2  # hidden hits closer than BACK_S to more others are a ball rattling about
# how the ball leaves the hitter (serve_flight)
FLIGHT_FROM_S = 0.3  # the reach is taken from this long after the hit ...
FLIGHT_TO_S = 1.0  # ... to this, and the rise over all of it
FLIGHT_STEP = 0.45  # the path breaks at a step over this many box heights a frame
FLIGHT_JUMP = 0.9  # or over this many at all

UNSEEN = "unseen"  # Event.kind of a hit inferred where the ball came back
# from a player it was not seen at (see `unseen`)

# the two hit models (keys in the models file): picture only, and picture
# with the sound of the ball on the racket
PICTURE = "video"
WITH_SOUND = "audio"
LABEL_HIT = "hit"  # tools/hit_labeler.py's kind of a hit; any other ends a rally

FEATURES = [
    "rel_y",  # ball height in the box: 0 head, 1 feet
    "rel_x",  # sideways from the box centre, box heights
    "log_box",  # box height, px (log): how far the player is
    "horiz_in",  # |vx| / |v| before
    "horiz_out",  # and after
    "log_speed_in",  # box heights per second (log)
    "log_speed_out",
    "log_ratio",  # speed out / in (log)
    "cos",  # cosine between the velocities
    "turn",  # |v_out - v_in| / max(|v_in|, |v_out|)
    "away_out",  # after: share of the motion away from the hitter's side
    "towards_in",  # before: share coming at the hitter's side
    "approach",  # distance to the box centre, box heights / s, before
    "recede",  # and after
    "dribble",  # 1 if a vertical bounce at the same player came shortly before
    "pause",  # seconds since the previous event (capped)
    "wrist",  # nearest wrist to the ball, box heights (capped); 2 if unknown
    "wrist_seen",  # 1 if the pose found the hitter's wrists
    "swing",  # racket wrist's top speed around the event, box heights / s (log)
    "swing_peak",  # top speed over the median speed (log): a sudden swing
    "arm_up",  # racket wrist above its shoulder, box heights
    "arm_out",  # racket wrist from its shoulder, box heights
    "no_in",  # 1 if the track starts here (no velocity before)
    "no_out",  # 1 if it ends here
    "in_gap",  # 1 if the event is inside a gap in the track
    "unseen",  # 1 if inferred: the ball came back from a player it was not seen at
    "depth",  # the hitter's distance from the net, metres
    "formation",  # share of the last FORMATION_S the players stood as for a serve
    "off_picture",  # 1 if the hitter is out of the picture at a side (fill_edges)
]


@dataclass
class Player:
    """A player as the hit stage knows them: name, box and where they stand."""

    name: str
    box: tuple[float, float, float, float]
    near: bool  # on the camera's half
    xy: tuple[float, float] = (0.0, 0.0)  # court metres
    off: bool = False  # out of the picture at a side edge (see fill_edges)


@dataclass
class HitCandidate:
    """A break in the ball's path that may be a hit, with its hitter and features."""

    event: Event
    frame: int  # video frame
    t: float
    hitter: Player | None
    features: dict[str, float] = field(default_factory=dict)
    options: list[Player] = field(default_factory=list)  # everyone at the ball
    pose: dict = field(default_factory=dict)  # name -> step -> (key points, box height)


def load_positions(path: Path | str) -> dict[int, list[Player]]:
    """`padelcam players --positions` output: video frame -> players."""
    out: dict[int, list[Player]] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "players" not in r:
                continue
            out[r["frame"]] = [
                Player(name, tuple(p["box"]), p["xy_m"][1] > NET_Y, tuple(p["xy_m"]))
                for name, p in r["players"].items()
            ]
    return out


def fill_holes(
    positions: dict[int, list[Player]], frames: list[int], fps: float
) -> dict[int, list[Player]]:
    """The positions with each player's short absences filled in: a box
    missing for up to HOLE_S between two of the player's boxes on the
    same half (hidden behind another player, lost in a swing) is drawn
    between them. A hit is often just there."""
    hole = round(HOLE_S * fps)
    out = {f: list(ps) for f, ps in positions.items()}
    seen: dict[str, list[tuple[int, Player]]] = {}
    for k, f in enumerate(frames):
        for p in positions.get(f, []):
            seen.setdefault(p.name, []).append((k, p))
    for rows in seen.values():
        for (k0, p0), (k1, p1) in itertools.pairwise(rows):
            if not 1 < k1 - k0 <= hole + 1 or p0.near != p1.near:
                continue
            for k in range(k0 + 1, k1):
                a = (k - k0) / (k1 - k0)
                box = tuple(u + (v - u) * a for u, v in zip(p0.box, p1.box))
                xy = tuple(u + (v - u) * a for u, v in zip(p0.xy, p1.xy))
                out.setdefault(frames[k], []).append(Player(p0.name, box, p0.near, xy))
    return out


def fill_edges(
    positions: dict[int, list[Player]],
    frames: list[int],
    fps: float,
    width: int,
) -> dict[int, list[Player]]:
    """The positions with the near players who stepped out of the picture
    at a side: a box at the left or right edge that vanishes and comes
    back at the same edge within EDGE_HOLD_S. Meanwhile the player stands
    just outside the picture, and a ball hit at that edge is theirs. Their
    box is put outside the edge (`off`), EDGE_W box heights wide, as tall
    as the taller of the boxes either side (one is often cut by the
    border), its bottom between theirs."""
    hold, edge = round(EDGE_HOLD_S * fps), EDGE_X * width
    out = {f: list(ps) for f, ps in positions.items()}
    seen: dict[str, list[tuple[int, Player]]] = {}
    for k, f in enumerate(frames):
        for p in positions.get(f, []):
            seen.setdefault(p.name, []).append((k, p))

    def side(p: Player) -> int:
        return -1 if p.box[0] <= edge else 1 if p.box[2] >= width - edge else 0

    for rows in seen.values():
        for (k0, p0), (k1, p1) in itertools.pairwise(rows):
            s0 = side(p0)
            if not 1 < k1 - k0 <= hold + 1 or not s0 or s0 != side(p1):
                continue
            if not (p0.near and p1.near):
                continue
            h = max(p0.box[3] - p0.box[1], p1.box[3] - p1.box[1])
            x1 = -EDGE_W * h if s0 < 0 else float(width)
            for k in range(k0 + 1, k1):
                a = (k - k0) / (k1 - k0)
                bottom = p0.box[3] + (p1.box[3] - p0.box[3]) * a
                xy = tuple(u + (v - u) * a for u, v in zip(p0.xy, p1.xy))
                box = (x1, bottom - h, x1 + EDGE_W * h, bottom)
                out.setdefault(frames[k], []).append(
                    Player(p0.name, box, True, xy, off=True)
                )
    return out


def at_ball(players: Iterable[Player], x: float, y: float) -> list[Player]:
    """Players whose box, widened by REACH box heights, holds the ball;
    those in the picture first, then the smallest box (furthest from the
    camera) first."""
    out = []
    for p in players:
        x1, y1, x2, y2 = p.box
        m = REACH * (y2 - y1)
        if x1 - m <= x <= x2 + m and y1 - m <= y <= y2 + m:
            out.append(p)
    return sorted(out, key=lambda p: (p.off, p.box[3] - p.box[1]))


def hitter(players: Iterable[Player], x: float, y: float) -> Player | None:
    """The player at the ball (see the module text), or None."""
    near = at_ball(players, x, y)
    return near[0] if near else None


# features from the ball's velocities, zero where a side is missing
_MOTION = (
    "horiz_in",
    "horiz_out",
    "log_speed_in",
    "log_speed_out",
    "log_ratio",
    "cos",
    "turn",
    "away_out",
    "towards_in",
)


def _horiz(v: np.ndarray) -> float:
    """How horizontal a velocity is: |vx| / |v|."""
    return float(abs(v[0]) / (np.linalg.norm(v) + 1e-9))


def _vertical(e: Event) -> bool:
    """Dropped straight down and caught on the way up."""
    return (
        e.v_in is not None
        and e.v_out is not None
        and _horiz(np.asarray(e.v_in)) <= VERTICAL
        and _horiz(np.asarray(e.v_out)) <= VERTICAL
    )


def _rate(track, k, step, box, fps) -> float:
    """Change of the ball's distance to the box centre, box heights per
    second, over SLOPE_S on one side of k (0 if too few points)."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    cx, cy = (x1 + x2) / 2, y1 + 0.35 * h
    reach = max(2, round(SLOPE_S * fps))
    ks = [
        j
        for j in range(k, k + step * (reach + 1), step)
        if 0 <= j < len(track) and track[j] is not None and track[j].seen
    ]
    if len(ks) < 2:
        return 0.0
    d = [math.hypot(track[j].x - cx, track[j].y - cy) / h for j in ks]
    return float(np.polyfit(np.asarray(ks, float), d, 1)[0] * fps)


def serving(players: Iterable[Player], name: str) -> bool:
    """The players stand as the rules have them for a serve by `name`:
    the server behind their service line, the partner at the net, the
    receivers deep on the other half (those in view)."""
    players = list(players)
    me = next((p for p in players if p.name == name), None)
    if me is None or abs(me.xy[1] - NET_Y) < SERVER_DEPTH_M:
        return False
    mates = [p for p in players if p.near == me.near and p.name != name]
    rcv = [p for p in players if p.near != me.near]
    return (
        bool(rcv)
        and all(abs(p.xy[1] - NET_Y) <= MATE_DEPTH_M for p in mates)
        and all(abs(p.xy[1] - NET_Y) >= RECEIVER_DEPTH_M for p in rcv)
    )


def unseen(
    evs: list[Event],
    track: list[BallPoint | None],
    frames: list[int],
    positions: dict[int, list[Player]],
    fps: float,
    frame_size: tuple[int, int],
) -> list[Event]:
    """Hits nobody saw: a ball that reappears after a gap is followed back
    along its arc (a quadratic through its first seen points) into the
    gap; where that arc passes closest to a player, relative to the
    player's size, within REACH, the player probably hit it. The gap is
    one a track starts after (START) or one the track bridges but whose
    arcs do not join (GAP): a hit hidden behind another player.

    The arcs also break where the ball is out of sight for other reasons,
    so a hidden hit must send the ball away: AWAY_H of the frame height in
    the BACK_S after it, not a ball bounced on the floor before a serve,
    caught, or knocking about a corner. A ball that leaves the picture at
    an edge and comes back at one (a lob over the top, a bounce off the
    glass behind the camera) was hit by nobody there, and a run of hidden
    hits close together (CROWD) is a ball rattling about the glass."""
    out = []
    back = round(BACK_S * fps)
    edge = EDGE_H * frame_size[1]
    for e in evs:
        if e.kind == START:
            k1 = e.k
        elif e.kind == GAP:  # its k is inside the gap: the ball comes back after it
            k1 = next(
                (j for j in range(e.k + 1, len(track)) if track[j] and track[j].seen),
                None,
            )
            if k1 is None:
                continue
        else:
            continue
        ks = [
            j
            for j in range(k1, min(len(track), k1 + back))
            if track[j] is not None and track[j].seen
        ][:BACK_POINTS]
        if len(ks) < 4:
            continue
        t = np.asarray(ks, float) - k1
        c = np.polyfit(t, np.array([(track[j].x, track[j].y) for j in ks]), 2)
        best = None
        for j in range(k1 - 1, max(-1, k1 - back), -1):
            if track[j] is not None and track[j].seen:
                break  # back at the ball we saw: not a hidden hit
            x, y = (np.polyval(c[:, i], j - k1) for i in range(2))
            for pl in positions.get(frames[j], []):
                x1, y1, x2, y2 = pl.box
                h = y2 - y1
                dx = max(x1 - x, 0.0, x - x2)
                dy = max(y1 - y, 0.0, y - y2)
                d = math.hypot(dx, dy) / h
                if d <= REACH and (best is None or d < best[0]):
                    best = (d, j, float(x), float(y))
        if best is None:
            continue
        _, j, x, y = best
        after = [
            track[q]
            for q in range(k1, min(len(track), k1 + back))
            if track[q] is not None and track[q].seen
        ]
        if max(math.hypot(b.x - x, b.y - y) for b in after) < AWAY_H * frame_size[1]:
            continue  # the ball stays at the player
        k0 = next(
            (q for q in range(k1 - 1, -1, -1) if track[q] and track[q].seen), None
        )
        if k0 is not None and all(
            _from_edge(track[q], frame_size) < edge for q in (k0, k1)
        ):
            continue  # out of the picture and back
        v = 2 * c[0] * (j - k1) + c[1]
        out.append(Event(j, x, y, None, (float(v[0]), float(v[1])), UNSEEN))
    return [e for e in out if sum(abs(o.k - e.k) <= back for o in out) <= CROWD]


def _from_edge(b: BallPoint, frame_size: tuple[int, int]) -> float:
    """Pixels from the ball to the nearest border of the picture."""
    w, h = frame_size
    return min(b.x, b.y, w - b.x, h - b.y)


def _formation(positions, frames, k, name, fps) -> float:
    """Share of the frames in the last FORMATION_S before k with the players in serve
    formation for `name`."""
    ks = range(max(0, k - round(FORMATION_S * fps)), k + 1)
    return float(np.mean([serving(positions.get(frames[j], []), name) for j in ks]))


def candidates(
    evs: list[Event],
    track: list[BallPoint | None],
    frames: list[int],
    times: list[float],
    positions: dict[int, list[Player]],
    fps: float,
    frame_size: tuple[int, int],
) -> list[HitCandidate]:
    """Events with their hitter and features (pose features left unknown;
    see add_pose); `frame_size` is the picture's (width, height). Near
    players who stepped out of the picture at a side are put just outside
    it (fill_edges). Hidden hits are looked for with the players' short
    absences filled in too (fill_holes): the hitter is often the one hidden."""
    edged = fill_edges(positions, frames, fps, frame_size[0])
    filled = fill_holes(edged, frames, fps)
    evs = sorted(
        [*evs, *unseen(evs, track, frames, filled, fps, frame_size)], key=lambda e: e.k
    )
    out = []
    for e in evs:
        at = filled if e.kind == UNSEEN else edged
        opts = at_ball(at.get(frames[e.k], []), e.x, e.y)
        out.append(
            HitCandidate(
                e, frames[e.k], times[e.k], opts[0] if opts else None, options=opts
            )
        )
    features(out, track, frames, positions, fps)
    return out


def _hitter_scale(c: HitCandidate) -> tuple[float, float]:
    """The hitter's box height (px; 200 without a hitter) that speeds and
    places are measured in, and which way is away from them in image y."""
    if c.hitter is None:
        return 200.0, 0.0
    _, y1, _, y2 = c.hitter.box
    return max(y2 - y1, 1.0), (-1.0 if c.hitter.near else 1.0)


def _box_features(
    c: HitCandidate, track: list[BallPoint | None], fps: float
) -> dict[str, float]:
    """Where the ball is against the hitter's box, how it comes at the box
    and leaves it, and how far the hitter stands from the net."""
    e, hb = c.event, c.hitter
    if hb is None:
        return {"rel_y": 0.5, "rel_x": 0.0, "log_box": math.log(200.0),
                "approach": 0.0, "recede": 0.0, "depth": 0.0,
                "off_picture": 0.0}  # fmt: skip
    x1, y1, x2, _ = hb.box
    h, _ = _hitter_scale(c)
    return {
        "rel_y": (e.y - y1) / h,
        "rel_x": abs((e.x - (x1 + x2) / 2) / h),
        "log_box": math.log(h),
        "approach": _rate(track, e.k, -1, hb.box, fps),
        "recede": _rate(track, e.k, 1, hb.box, fps),
        "depth": abs(hb.xy[1] - NET_Y),
        "off_picture": float(hb.off),
    }


def _flight_features(c: HitCandidate, fps: float) -> dict[str, float]:
    """How the ball moves before and after the break (speeds in the
    hitter's box heights), and what kind of break it is."""
    e = c.event
    h, sign = _hitter_scale(c)
    f = {
        "no_in": float(e.v_in is None),
        "no_out": float(e.v_out is None),
        "in_gap": float(e.kind == GAP),
        "unseen": float(e.kind == UNSEEN),
        **dict.fromkeys(_MOTION, 0.0),
    }
    if e.v_in is not None:
        vin = np.asarray(e.v_in)
        s_in = np.linalg.norm(vin) * fps / h
        f["horiz_in"] = _horiz(vin)
        f["log_speed_in"] = math.log(s_in + 0.1)
        f["towards_in"] = float(-sign * vin[1] / (np.linalg.norm(vin) + 1e-9))
    if e.v_out is not None:
        vout = np.asarray(e.v_out)
        s_out = np.linalg.norm(vout) * fps / h
        f["horiz_out"] = _horiz(vout)
        f["log_speed_out"] = math.log(s_out + 0.1)
        f["away_out"] = float(sign * vout[1] / (np.linalg.norm(vout) + 1e-9))
    if e.v_in is not None and e.v_out is not None:
        n_in, n_out = np.linalg.norm(vin), np.linalg.norm(vout)
        f["log_ratio"] = math.log((s_out + 0.1) / (s_in + 0.1))
        f["cos"] = float(vin @ vout / (n_in * n_out + 1e-9))
        f["turn"] = float(np.linalg.norm(vout - vin) / (max(n_in, n_out) + 1e-9))
    return f


def _context_features(
    out: list[HitCandidate],
    i: int,
    frames: list[int],
    positions: dict[int, list[Player]],
    fps: float,
) -> dict[str, float]:
    """What came before candidate i: a pre-serve bounce at the same
    player, the pause since the last break, the players in serve
    formation."""
    c, hb = out[i], out[i].hitter
    dribble = hb is not None and any(
        o.hitter is not None and o.hitter.name == hb.name and _vertical(o.event)
        for o in out[:i]
        if c.t - o.t <= DRIBBLE_S
    )
    return {
        "dribble": float(dribble),
        "pause": min(3.0, c.t - out[i - 1].t) if i else 3.0,
        "formation": 0.0
        if hb is None
        else _formation(positions, frames, c.event.k, hb.name, fps),
    }


def features(
    out: list[HitCandidate],
    track: list[BallPoint | None],
    frames: list[int],
    positions: dict[int, list[Player]],
    fps: float,
) -> None:
    """(Re)compute every candidate's features (FEATURES) for its current
    hitter: the ball against the hitter's box, its flight either side,
    what came before, and the hitter's pose."""
    for i, c in enumerate(out):
        c.features = {
            **_box_features(c, track, fps),
            **_flight_features(c, fps),
            **_context_features(out, i, frames, positions, fps),
            **_pose_features(c),
        }


_POSE = (
    "wrist",
    "wrist_seen",
    "swing",
    "swing_peak",
    "arm_up",
    "arm_out",
)


def _racket(kp, x, y) -> int | None:
    """Index into WRISTS of the wrist nearest the ball, or None."""
    seen = [i for i, w in enumerate(WRISTS) if kp[w, 2] >= KEY_CONF]
    if not seen:
        return None
    return min(
        seen, key=lambda i: math.hypot(kp[WRISTS[i], 0] - x, kp[WRISTS[i], 1] - y)
    )


def _pose_features(c: HitCandidate) -> dict[str, float]:
    """The pose features of a candidate (wrist near the ball, arm, swing speed) from its
    hitter's poses."""
    f = dict.fromkeys(_POSE, 0.0)
    f["wrist"] = 2.0
    steps = c.pose.get(c.hitter.name) if c.hitter is not None else None
    if not steps or 0 not in steps:
        return f
    kp, h = steps[0]
    i = _racket(kp, c.event.x, c.event.y)
    if i is None:
        return f
    w, sh = WRISTS[i], SHOULDERS[i]
    f["wrist"] = min(math.hypot(kp[w, 0] - c.event.x, kp[w, 1] - c.event.y) / h, 2.0)
    f["wrist_seen"] = 1.0
    if kp[sh, 2] >= KEY_CONF:
        f["arm_up"] = float((kp[sh, 1] - kp[w, 1]) / h)
        f["arm_out"] = float(math.hypot(kp[w, 0] - kp[sh, 0], kp[w, 1] - kp[sh, 1]) / h)
    order = sorted(steps)
    speeds = []  # (mid step, box heights per second)
    for a, b in itertools.pairwise(order):
        (ka, ha), (kb, hb) = steps[a], steps[b]
        if ka[w, 2] >= KEY_CONF and kb[w, 2] >= KEY_CONF:
            d = math.hypot(kb[w, 0] - ka[w, 0], kb[w, 1] - ka[w, 1]) / ((ha + hb) / 2)
            speeds.append(((a + b) / 2, d / ((b - a) * SWING_S)))
    if speeds:
        v = np.array([s for _, s in speeds])
        f["swing"] = math.log(v.max() + 0.1)
        f["swing_peak"] = math.log(v.max() + 0.1) - math.log(np.median(v) + 0.1)
    return f


def _pose_jobs(
    cands: list[HitCandidate],
    frames: list[int],
    positions: dict[int, list[Player]],
    fps: float,
) -> dict[int, list[tuple[HitCandidate, Player, int, tuple]]]:
    """Who to pose in which video frame: per frame, (candidate, player,
    step, box) for the hitter (or, where players of both halves are at
    the ball, each of them) at the event and SWING_S before and after."""
    step = max(1, round(SWING_S * fps))
    jobs: dict[int, list[tuple[HitCandidate, Player, int, tuple]]] = {}
    for c in cands:
        if c.hitter is None:
            continue
        both = len({p.near for p in c.options}) == 2
        for pl in c.options if both else [c.hitter]:
            for s_ in STEPS:
                k = min(max(c.event.k + s_ * step, 0), len(frames) - 1)
                box = next(
                    (p.box for p in positions.get(frames[k], []) if p.name == pl.name),
                    pl.box,
                )
                jobs.setdefault(frames[k], []).append((c, pl, s_, box))
    return jobs


def _hitter_by_wrist(c: HitCandidate) -> Player | None:
    """Of the players at the ball, the one whose wrist is nearest it at
    the event (in their own box heights); None if no wrist is seen."""
    best = None
    for pl in c.options:
        got = c.pose.get(pl.name, {}).get(0)
        if got is None:
            continue
        kp, h = got
        i = _racket(kp, c.event.x, c.event.y)
        if i is None:
            continue
        w = kp[WRISTS[i]]
        d = math.hypot(w[0] - c.event.x, w[1] - c.event.y) / h
        if best is None or d < best[0]:
            best = (d, pl)
    return None if best is None else best[1]


def add_pose(
    cands: list[HitCandidate],
    video: Path | str,
    model_path: Path | str,
    track: list[BallPoint | None],
    frames: list[int],
    positions: dict[int, list[Player]],
    fps: float,
) -> None:
    """Pose each hitter at the event and SWING_S before and after it (a
    stroke is a fast swing of the arm; a ball pushed back to a partner
    between points is not), on a crop scaled so the player is about
    256 px tall. Where players of both halves are at the ball (a near
    player's box covers the far court), every one of them is posed and
    the hitter is the one whose wrist is nearest the ball. Then every
    candidate's features are computed again."""
    from ultralytics import YOLO

    jobs = _pose_jobs(cands, frames, positions, fps)
    if not jobs:
        return
    model = YOLO(str(model_path))
    for frame, im in frames_at(video, sorted(jobs)):
        for c, pl, s_, box in jobs[frame]:
            kp = pose.crop(model, im, box)
            if kp is not None:
                c.pose.setdefault(pl.name, {})[s_] = (kp, box[3] - box[1])
    for c in cands:
        if c.hitter is not None and len({p.near for p in c.options}) == 2:
            c.hitter = _hitter_by_wrist(c) or c.hitter
    features(cands, track, frames, positions, fps)


@dataclass
class Decoder:
    """The prices `best_chain` weighs a chain of hits by, in log-odds. (The
    name is kept: models files store it.)"""

    bias: float = -2.5  # an event is worth its log-odds minus this
    serve_start: float = 1.0  # opening a rally with the players set for a serve
    other_start: float = 3.0  # opening it any other way
    same_side: float = 2.0  # the same pair twice in a row within a rally


class Model:
    """Gradient-boosted trees on a fixed list of features, and the chain
    prices (Decoder) that go with them."""

    def __init__(self, features: list[str], est, decoder: Decoder):
        self.features = list(features)
        self.est = est
        self.decoder = decoder

    @classmethod
    def fit(
        cls, X: np.ndarray, y: np.ndarray, features: list[str], decoder: Decoder
    ) -> Model:
        return cls(features, trees.classifier().fit(X, y), decoder)

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return trees.log_odds(self.est, X, 1e-4)


def save_models(path: Path | str, models: dict[str, Model]) -> None:
    """Models by name (PICTURE, WITH_SOUND) into one file."""
    import pickle

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({k: (m.features, m.est, m.decoder) for k, m in models.items()}, f)


def load_models(path: Path | str) -> dict[str, Model]:
    """The hit models from a file made by `padelcam hits-train`."""
    import pickle

    with open(path, "rb") as f:  # our own file, made by `padelcam hits-train`
        d = pickle.load(f)
    return {k: Model(*v) for k, v in d.items()}


def matrix(cands: list[HitCandidate], names: list[str] | None = None) -> np.ndarray:
    """The candidates' features as rows of a matrix, in the order of `names`."""
    names = FEATURES if names is None else names
    return np.array([[c.features[f] for f in names] for c in cands], float).reshape(
        -1, len(names)
    )


def best_chain(
    cands: list[HitCandidate], log_odds: np.ndarray, prices: Decoder | None = None
) -> list[HitCandidate]:
    """The hits: the chain of candidates with the largest total price.

    Hits in a chain are at a player and at least MIN_GAP_S apart. Each
    earns its log-odds less `prices.bias`; within a rally a pair hitting
    twice in a row pays `same_side`; a hit more than RALLY_GAP_S after the
    one before starts a rally and pays a start price, less from the serve
    formation. Exact, by dynamic programming in time order (see the module
    text)."""
    prices = prices or Decoder()
    order = [i for i in np.argsort([c.t for c in cands]) if cands[i].hitter is not None]
    # a candidate below this could never pay its way, even inside a rally
    order = [i for i in order if log_odds[i] - prices.bias > -1.0]
    t = np.array([cands[i].t for i in order])
    best = np.zeros(len(order))  # the price of the best chain ending at each
    prev = np.full(len(order), -1)  # the hit before it in that chain, -1 if none
    closed = 0.0  # best chain that ended over RALLY_GAP_S ago (or nothing)
    closed_at = -1
    first_open = 0  # the first candidate less than RALLY_GAP_S back
    for k, i in enumerate(order):
        cand = cands[i]
        while first_open < k and t[k] - t[first_open] > RALLY_GAP_S:
            if best[first_open] > closed:
                closed, closed_at = best[first_open], first_open
            first_open += 1
        gain = float(log_odds[i]) - prices.bias
        from_formation = cand.features.get("formation", 0.0) > 0.5
        start = prices.serve_start if from_formation else prices.other_start
        # this hit starts a rally after the best chain that has ended ...
        best[k], prev[k] = closed + gain - start, closed_at if closed > 0 else -1
        # ... or follows an earlier hit of the same rally
        for j in range(first_open, k):
            if t[k] - t[j] < MIN_GAP_S:
                continue
            price = best[j] + gain
            if cands[order[j]].hitter.near == cand.hitter.near:
                price -= prices.same_side
            if price > best[k]:
                best[k], prev[k] = price, j
    if not order or best.max() <= 0:
        return []
    k = int(np.argmax(best))
    out = []
    while k >= 0:
        out.append(cands[order[k]])
        k = int(prev[k])
    return out[::-1]


TOL_S = 0.3  # a reported hit this close to a hand-labelled one is right
TARGET_S = 0.2  # for training: the candidate nearest a labelled hit, this close


def load_labels(
    path: Path | str,
) -> tuple[list[float], list[tuple[float, float, bool]]]:
    """tools/hit_labeler.py output: the hit times, and (first hit, end,
    closed) of each rally; one the labels leave open ends a second after
    its last hit."""
    import csv

    hits_t, spans, first, last = [], [], None, None
    with open(path) as f:
        for r in csv.DictReader(f):
            t = float(r["t"])
            if r["kind"] == LABEL_HIT:
                hits_t.append(t)
                first = t if first is None else first
                last = t
            elif first is not None:
                spans.append((first, t, True))
                first = None
    if first is not None:
        spans.append((first, last + 1.0, False))
    return sorted(hits_t), spans


def targets(
    cands: list[HitCandidate], hit_times: list[float], tol: float = TARGET_S
) -> np.ndarray:
    """1 for the candidate nearest each labelled hit (within tol), else 0."""
    y = np.zeros(len(cands))
    t = np.array([c.t for c in cands])
    for h in hit_times:
        if len(t):
            i = int(np.argmin(np.abs(t - h)))
            if abs(t[i] - h) <= tol:
                y[i] = 1
    return y


def score(
    chosen: list[HitCandidate], hit_times: list[float], tol: float = TOL_S
) -> tuple[int, int, int]:
    """(right, reported, labelled): each labelled hit matches one report."""
    used: set[float] = set()
    right = 0
    for c in chosen:
        m = [h for h in hit_times if abs(h - c.t) <= tol and h not in used]
        if m:
            used.add(min(m, key=lambda h: abs(h - c.t)))
            right += 1
    return right, len(chosen), len(hit_times)


def save(path: Path | str, header: dict, cands: list[HitCandidate]) -> None:
    """Candidates with their hitter and features, one JSON line each."""
    with open(path, "w") as f:
        f.write(json.dumps({"header": header}) + "\n")
        for c in cands:
            e, hb = c.event, c.hitter
            row = {
                "frame": c.frame,
                "t": round(c.t, 3),
                "k": e.k,
                "kind": e.kind,
                "xy": [round(e.x, 1), round(e.y, 1)],
                "hitter": None
                if hb is None
                else {
                    "name": hb.name,
                    "near": hb.near,
                    "box": [round(v) for v in hb.box],
                },
                "features": {k: round(v, 4) for k, v in c.features.items()},
            }
            f.write(json.dumps(row) + "\n")


def load(path: Path | str) -> tuple[dict, list[HitCandidate]]:
    """The candidates back from `save`."""
    header, out = {}, []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "header" in r:
                header = r["header"]
                continue
            h = r["hitter"]
            out.append(
                HitCandidate(
                    Event(r["k"], *r["xy"], None, None, r["kind"]),
                    r["frame"],
                    r["t"],
                    None
                    if h is None
                    else Player(h["name"], tuple(h["box"]), h["near"]),
                    r["features"],
                )
            )
    return header, out


def serve_flight(c: HitCandidate, track, times) -> tuple[float, float]:
    """How the ball leaves `c`'s hitter, in heights of the hitter's box:
    its farthest point from the box centre FLIGHT_FROM_S to FLIGHT_TO_S
    after the hit, and how far it rises above the elbows (from the pose
    at the hit, else a third of the way down the box) on its unbroken
    path. `track` is the ball track, `times` its seconds. -9 for a ball
    not seen."""
    k0, t0 = c.event.k, times[c.event.k]
    x0, y0, x1, y1 = c.hitter.box
    h = y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    reach, top, (px, py, pk) = -9.0, None, (c.event.x, c.event.y, k0)
    broken = False
    for k in range(k0 + 1, len(track)):
        if times[k] > t0 + FLIGHT_TO_S:
            break
        q = track[k]
        if q is None or not q.seen:
            continue
        if times[k] > t0 + FLIGHT_FROM_S:
            reach = max(reach, float(np.hypot(q.x - cx, q.y - cy)) / h)
        jump = (
            np.hypot(q.x - px, q.y - py) > min(FLIGHT_STEP * (k - pk), FLIGHT_JUMP) * h
        )
        broken = broken or jump
        if not broken:
            top = q.y if top is None else min(top, q.y)
            px, py, pk = q.x, q.y, k
    if top is None:
        return reach, -9.0
    kp = c.pose.get(c.hitter.name, {}).get(0, (None,))[0]
    elbows = np.zeros((0, 3)) if kp is None else kp[[pose.L_ELBOW, pose.R_ELBOW]]
    elbows = elbows[elbows[:, 2] > 0.3]
    ref = elbows[:, 1].mean() if len(elbows) else y0 + 0.3 * h
    return reach, float(ref - top) / h


def build(
    ball: Path | str,
    court: Path | str,
    tracks: Path | str,
    positions: Path | str,
    video: Path | str,
    pose_weights: Path | str,
    sound: Path | str | None = None,
) -> tuple[dict, list[HitCandidate], dict[str, float]]:
    """What `padelcam hit-candidates` writes: a header and the candidates
    with their features, from the ball candidates, the court, the people
    tracks and the players' positions; the pose from `video`, the sound
    from `sound` if given. Also seconds spent per part."""
    import time

    from padelcam import audio, catches, config
    from padelcam.ball.detect import read_candidates
    from padelcam.ball.events import events, net_stops
    from padelcam.ball.reject import rejector
    from padelcam.ball.track import ball_track

    t0 = time.perf_counter()
    ball_header, rows = read_candidates(ball)
    fps = ball_header["fps"]
    frames = [r[0] for r in rows]
    times = [r[1] for r in rows]
    track = ball_track(
        [r[2] for r in rows], fps, rejector(fps, Path(court), Path(tracks), frames)
    )
    pos = load_positions(positions)
    evs = events(track, fps)
    cands = candidates(evs, track, frames, times, pos, fps, ball_header["frame_size"])
    t1 = time.perf_counter()
    add_pose(cands, video, pose_weights, track, frames, pos, fps)
    caught = catches.find(
        evs,
        track,
        frames,
        times,
        pos,
        fps,
        ball_header["frame_size"],
        video,
        pose_weights,
    )
    t2 = time.perf_counter()
    # for `padelcam rallies`: how the ball leaves each hitter, where it
    # stops at the net and where it is caught
    for c in cands:
        if c.hitter is not None:
            reach, rise = serve_flight(c, track, times)
            c.features.update(serve_reach=reach, serve_rise=rise)
    cfg = config.load(Path(court))
    hom, lens = cfg.homography(), cfg.lens_model()
    stops = net_stops(track, times, lambda xy: hom.to_metres(lens.undistort(xy)), fps)
    header = {
        "ball": str(ball),
        "video": str(video),
        "fps": fps,
        "audio": None,
        "net_stops": [round(x, 3) for x in stops],
        "catches": [round(x, 3) for x in caught],
    }
    if sound is not None and times:
        lag = audio.tag(cands, sound, times[0], times[-1])
        if lag is not None:
            header["audio"] = {"source": str(sound), "delay_s": lag}
    took = {"path": t1 - t0, "pose": t2 - t1, "rest": time.perf_counter() - t2}
    return header, cands, took


def choose(
    cands: list[HitCandidate], header: dict, model_path: Path | str, no_audio: bool
) -> tuple[list[HitCandidate], bool]:
    """The hits among the candidates, and whether the sound was used: it is
    where the candidates have it, the models file has a model for it and
    `no_audio` is not set."""
    models = load_models(model_path)
    with_sound = bool(header.get("audio")) and not no_audio and WITH_SOUND in models
    m = models[WITH_SOUND if with_sound else PICTURE]
    return best_chain(
        cands, m.log_odds(matrix(cands, m.features)), m.decoder
    ), with_sound


def train(plan: list[dict]) -> tuple[dict[str, Model], list[str]]:
    """The hit models, PICTURE and WITH_SOUND, from a plan of {candidates,
    labels} windows; the second only from windows that have sound. Also a
    line of report per model."""
    from padelcam import audio

    sets = []
    for s in plan:
        _, cands = load(s["candidates"])
        hit_t, _ = load_labels(s["labels"])
        sets.append((cands, targets(cands, hit_t)))
    names = {PICTURE: FEATURES, WITH_SOUND: FEATURES + audio.FEATURES}
    decoders = {PICTURE: Decoder(bias=-2.5), WITH_SOUND: Decoder(bias=-2.75)}
    models, report = {}, []
    for kind, feats in names.items():
        use = [(c, y) for c, y in sets if c and all(f in c[0].features for f in feats)]
        if not use:
            report.append(f"{kind}: no candidates with these features, skipped")
            continue
        X = np.vstack([matrix(c, feats) for c, _ in use])
        y = np.concatenate([y for _, y in use])
        models[kind] = Model.fit(X, y, feats, decoders[kind])
        report.append(
            f"{kind}: {len(use)} windows, {int(y.sum())} hits of {len(y)} candidates"
        )
    return models, report


def write_csv(path: Path | str, chosen: list[HitCandidate], rally_of=None) -> None:
    """The hits, one row each; with `rally_of` (id of a candidate -> rally
    number) a rally column too."""
    import csv

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "t", "player", "half", "x", "y"]
            + (["rally"] if rally_of is not None else [])
        )
        for c in chosen:
            w.writerow(
                [
                    c.frame,
                    f"{c.t:.3f}",
                    c.hitter.name,
                    "near" if c.hitter.near else "far",
                    round(c.event.x),
                    round(c.event.y),
                ]
                + ([rally_of[id(c)]] if rally_of is not None else [])
            )


def score_text(chosen: list[HitCandidate], labels: Path | str) -> str:
    """Recall and precision against hand labels, as a line of text."""
    hit_t, _ = load_labels(labels)
    right, reported, labelled = score(chosen, hit_t)
    return (
        f"within {TOL_S} s: recall {right}/{labelled} "
        f"{100 * right / max(labelled, 1):.1f} %, precision {right}/{reported} "
        f"{100 * right / max(reported, 1):.1f} %"
    )
