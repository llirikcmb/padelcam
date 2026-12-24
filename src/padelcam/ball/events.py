"""Where the ball's path breaks: hits, bounces, a ball caught or dropped.

A ball in free flight draws a smooth arc in the image (a parabola, near
enough, over a second or so). The track is cut into the fewest pieces
that each fit a quadratic within a few pixels; neighbouring pieces share
their end point, and those shared points are the events. Whether an event
is a hit is for padelcam.play.hits to say.

A racket often hides the ball at the very moment it hits it, and a served
ball is often first seen only after the serve. So gaps give events too:
where the path on both sides of a gap cannot be one smooth arc, the
event goes inside the gap, at the time the two sides' straight-line
extrapolations come closest; where the track starts or ends, the event
is the first or last seen point, with a velocity on one side only.

The velocity on each side of an event is a straight-line fit over a few
seen points (padelcam.ball.track's seen positions only, never filled
ones), short enough not to reach the next event and long enough to
average out a pixel or two of jitter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padelcam.ball.track import BallPoint as Point
from padelcam.ball.track import at, xy_at
from padelcam.geometry.court import NET_Y

# Event.kind, what found the event
CORNER = "corner"  # the seen path bends: one smooth arc ends and the next begins
GAP = "gap"  # the arcs either side of a gap in the track do not join
START = "start"  # the first seen point after a gap too long (BRIDGE_S) or too
# thinly seen on one side to join across
END = "end"  # the last seen point before such a gap

# the ball meets the net (net_stops): a break in its path this near the
# net line, with every point after it for NET_SETTLE_S this near too (or none)
NET_BAND_M = 0.7
NET_STAY_M = 1.5
NET_SETTLE_S = 0.5

RMS_PX = 2.0  # a piece fits its quadratic this well
MAX_PX = 5.0  # and no point is further off than this
MAX_GAP_S = 0.3  # a longer gap in the track ends a run
MAX_PIECE_S = 1.5
SIDE_POINTS = 4  # points on each side for the velocities
SIDE_S = 0.25  # no further than this from the event
MIN_GAP_FRAMES = 3  # unseen frames that make a gap worth its own event
BRIDGE_S = 1.0  # a longer gap: the track ends and a new one starts


@dataclass
class Event:
    """A break in the ball's path: where it is and how it moves either side."""

    k: int  # index into the track (processed frames)
    x: float
    y: float
    v_in: tuple[float, float] | None  # px per frame, before the event
    v_out: tuple[float, float] | None  # after it
    kind: str = CORNER  # what found it: CORNER, GAP, START, END (or play.hits.UNSEEN)


def _runs(track: list[Point | None], fps: float) -> list[list[int]]:
    """Seen positions, split where the track has a gap over MAX_GAP_S."""
    gap = max(1, round(MAX_GAP_S * fps))
    runs: list[list[int]] = []
    for k, p in enumerate(track):
        if p is None or not p.seen:
            continue
        if runs and k - runs[-1][-1] <= gap:
            runs[-1].append(k)
        else:
            runs.append([k])
    return runs


def _fits(t: np.ndarray, p: np.ndarray) -> bool:
    """Whether one smooth arc (a quadratic, a line for fewer than four points) runs
    through the points."""
    deg = 2 if len(t) >= 4 else 1
    m = t.mean()
    c = np.polyfit(t - m, p, deg)
    res = p - np.stack([np.polyval(c[:, i], t - m) for i in range(2)], axis=1)
    e = np.linalg.norm(res, axis=1)
    return bool(np.sqrt((e**2).mean()) <= RMS_PX and e.max() <= MAX_PX)


def corners(track: list[Point | None], fps: float) -> list[int]:
    """Track indices where one smooth piece of the path ends and the next
    begins (fewest pieces, by dynamic programming over each run)."""
    longest = max(3, round(MAX_PIECE_S * fps))
    out: list[int] = []
    for run in _runs(track, fps):
        n = len(run)
        if n < 3:
            continue
        t = np.asarray(run, float)
        p = xy_at(track, run)
        best = [0] + [n] * (n - 1)  # pieces needed to reach point j
        prev = [-1] * n
        for j in range(1, n):
            for i in range(max(0, j - longest), j - 1):
                if best[i] + 1 < best[j] and _fits(t[i : j + 1], p[i : j + 1]):
                    best[j], prev[j] = best[i] + 1, i
            if prev[j] < 0:  # nothing fits: the track jumped here
                best[j], prev[j] = best[j - 1] + 1, j - 1
        cuts = []
        j = prev[n - 1]
        while j > 0:
            cuts.append(run[j])
            j = prev[j]
        out.extend(sorted(cuts))
    return out


def _side(track: list[Point | None], k: int, step: int, reach: int) -> list[int]:
    """Seen points next to k, going `step` (-1 back, 1 forward), at most SIDE_POINTS and
    `reach` frames."""
    out: list[int] = []
    j = k + step
    while 0 <= j < len(track) and len(out) < SIDE_POINTS and abs(j - k) <= reach:
        p = track[j]
        if p is not None and p.seen:
            out.append(j)
        j += step
    return out


def _velocity(track: list[Point | None], ks: list[int]) -> tuple[float, float]:
    """The ball's velocity (px per frame) from a straight-line fit through the seen
    points ks."""
    t = np.asarray(ks, float)
    p = xy_at(track, ks)
    v = np.polyfit(t, p, 1)[0]
    return float(v[0]), float(v[1])


def _seen(track: list[Point | None]) -> list[int]:
    """Indices of the seen points of the track."""
    return [k for k, p in enumerate(track) if p is not None and p.seen]


def _line(track, ks):
    """Straight-line fit p(t) = a + b t over the seen points ks."""
    t = np.asarray(ks, float)
    p = xy_at(track, ks)
    b, a = np.polyfit(t, p, 1)
    return a, b


def gaps(track: list[Point | None], fps: float) -> list[Event]:
    """Events inside gaps and where the track starts or ends (see the
    module text)."""
    reach = max(2, round(SIDE_S * fps))
    bridge = round(BRIDGE_S * fps)
    seen = _seen(track)
    out = []
    for k0, k1 in zip([None, *seen], [*seen, None], strict=True):
        if k0 is not None and k1 is not None and k1 - k0 - 1 < MIN_GAP_FRAMES:
            continue
        before = [] if k0 is None else sorted([k0, *_side(track, k0, -1, reach)])
        after = [] if k1 is None else sorted([k1, *_side(track, k1, 1, reach)])
        if (
            k0 is not None
            and k1 is not None
            and k1 - k0 <= bridge
            and len(before) >= 2
            and len(after) >= 2
        ):
            ks = before + after
            t = np.asarray(ks, float)
            p = xy_at(track, ks)
            if len(ks) >= 4 and _fits(t, p):
                continue  # one arc through the gap: the ball was only hidden
            a0, b0 = _line(track, before)
            a1, b1 = _line(track, after)
            ts = np.arange(k0, k1 + 1, dtype=np.float64)
            d = np.linalg.norm(
                (a0 + np.outer(ts, b0)) - (a1 + np.outer(ts, b1)), axis=1
            )
            kt = ts[int(np.argmin(d))]
            x, y = ((a0 + b0 * kt) + (a1 + b1 * kt)) / 2
            vin, vout = (float(b0[0]), float(b0[1])), (float(b1[0]), float(b1[1]))
            out.append(Event(int(kt), float(x), float(y), vin, vout, GAP))
            continue
        if k0 is not None and len(before) >= 2:
            q = at(track, k0)
            out.append(Event(k0, q.x, q.y, _velocity(track, before), None, END))
        if k1 is not None and len(after) >= 2:
            q = at(track, k1)
            out.append(Event(k1, q.x, q.y, None, _velocity(track, after), START))
    return out


def events(track: list[Point | None], fps: float) -> list[Event]:
    """Every corner with at least two seen points on each side, and the
    gap, start and end events, in time order."""
    reach = max(2, round(SIDE_S * fps))
    out = gaps(track, fps)
    for k in corners(track, fps):
        before = _side(track, k, -1, reach)
        after = _side(track, k, 1, reach)
        if len(before) < 2 or len(after) < 2:
            continue
        p = at(track, k)
        out.append(
            Event(
                k,
                p.x,
                p.y,
                _velocity(track, sorted([k, *before])),
                _velocity(track, sorted([k, *after])),
            )
        )
    return sorted(out, key=lambda e: e.k)


def net_stops(track, times, ground, fps: float) -> list[float]:
    """Times the ball meets the net and stays there: a break in its path
    within NET_BAND_M of the net line, over the court, with every point
    of the track (seen or filled) in the next NET_SETTLE_S within
    NET_STAY_M of the net line (or none: it fell).
    `ground(xy_px)` maps image pixels to court metres."""
    seen = [(times[k], p) for k, p in enumerate(track) if p is not None]
    if not seen:
        return []
    ts = np.array([t for t, _ in seen])
    g = ground(np.array([[p.x, p.y] for _, p in seen], float))
    out = []
    for e in events(track, fps):
        x, y = ground(np.array([[e.x, e.y]], float))[0]
        if abs(y - NET_Y) > NET_BAND_M or not -0.5 <= x <= 10.5:
            continue
        te = times[e.k]
        after = (ts > te) & (ts <= te + NET_SETTLE_S)
        if np.all(np.abs(g[after, 1] - NET_Y) <= NET_STAY_M):
            out.append(float(te))
    return sorted(set(out))
