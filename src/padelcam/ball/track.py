"""From per-frame ball candidates to one ball track, offline.

1. Tracklets. Candidates are linked frame to frame by a constant-velocity
   prediction (Hungarian matching, gated): a tracklet is a stretch of
   smooth flight. It breaks where the ball changes direction (a hit, a
   bounce, the glass) or vanishes for more than MAX_GAP_S; that is fine,
   the next tracklet starts there.
2. Choice. There is one ball in play, so the ball track is the set of
   non-overlapping tracklets with the largest total weight (weighted
   interval scheduling, exact). A tracklet weighs the sum over its points
   of (peak - PEAK_BIAS): a long confident flight beats a flicker, and a
   run of weak peaks below the bias weighs nothing. Tracklets shorter than
   MIN_POINTS and still ones (a ball lying on the floor, a lamp) are left
   out; "still" is an extent under STILL_PX over the whole tracklet.
3. Gaps. Between two chosen points less than MAX_FILL_S apart the ball is
   interpolated (linear in time) and marked as such.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_GAP_S = 0.12  # a tracklet may skip frames up to this long
GATE_PX = 40.0  # around the prediction, plus GATE_SPEED of the speed
GATE_SPEED = 0.5
FIRST_STEP_PX = 120.0  # px per frame at 25 fps a new tracklet may jump
MIN_POINTS = 4
STILL_PX = 12.0
PEAK_BIAS = 0.35
MAX_FILL_S = 0.3
OVERLAP = 1  # frames at a tracklet's ends that may be cut for free (a hit frame)
CUT_COST = 1.0  # entering or leaving a tracklet in its middle


@dataclass
class Tracklet:
    id: int
    frames: list[int] = field(default_factory=list)
    xy: list[tuple[float, float]] = field(default_factory=list)
    peak: list[float] = field(default_factory=list)

    @property
    def first(self) -> int:
        return self.frames[0]

    @property
    def last(self) -> int:
        return self.frames[-1]

    @property
    def weight(self) -> float:
        return float(sum(p - PEAK_BIAS for p in self.peak))

    @property
    def extent(self) -> float:
        a = np.asarray(self.xy)
        return float(np.hypot(*(a.max(axis=0) - a.min(axis=0))))

    def predict(self, frame: int) -> tuple[float, float, float]:
        """(x, y, speed px/frame) expected at `frame`."""
        x, y = self.xy[-1]
        if len(self.frames) < 2:
            return x, y, 0.0
        df = self.frames[-1] - self.frames[-2]
        vx = (self.xy[-1][0] - self.xy[-2][0]) / df
        vy = (self.xy[-1][1] - self.xy[-2][1]) / df
        k = frame - self.frames[-1]
        return x + vx * k, y + vy * k, float(np.hypot(vx, vy))


@dataclass
class BallPoint:
    x: float
    y: float
    kind: str  # "seen" or "filled"
    tracklet: int


def tracklets(
    cands: list[list[tuple[float, float, float, float]]], fps: float
) -> list[Tracklet]:
    """cands[i]: (x, y, score, peak) of frame i."""
    max_gap = max(1, round(MAX_GAP_S * fps))
    first_step = FIRST_STEP_PX * 25.0 / fps
    alive: list[Tracklet] = []
    done: list[Tracklet] = []
    nid = 0
    for i, cs in enumerate(cands):
        still = []
        for tr in alive:
            (done if i - tr.last > max_gap else still).append(tr)
        alive = still
        if not cs:
            continue
        taken: set[int] = set()
        if alive:
            cost = np.full((len(alive), len(cs)), 1e9)
            for a, tr in enumerate(alive):
                px, py, v = tr.predict(i)
                k = i - tr.last
                gate = (
                    first_step * k
                    if len(tr.frames) < 2
                    else (GATE_PX + GATE_SPEED * v) * k
                )
                for b, (x, y, _, _) in enumerate(cs):
                    d = float(np.hypot(x - px, y - py))
                    if d <= gate:
                        cost[a, b] = d
            rows, cols = linear_sum_assignment(cost)
            for a, b in zip(rows, cols, strict=True):
                if cost[a, b] < 1e9:
                    x, y, _, p = cs[b]
                    alive[a].frames.append(i)
                    alive[a].xy.append((x, y))
                    alive[a].peak.append(p)
                    taken.add(b)
        for b, (x, y, _, p) in enumerate(cs):
            if b not in taken:
                alive.append(Tracklet(nid, [i], [(x, y)], [p]))
                nid += 1
    done.extend(alive)
    return sorted(done, key=lambda t: (t.first, t.id))


def _eligible(t: Tracklet) -> bool:
    return len(t.frames) >= MIN_POINTS and t.extent >= STILL_PX and t.weight > 0


def choose(tracks: list[Tracklet], n_frames: int) -> list[tuple[int, int] | None]:
    """Which tracklet is the ball in each frame: (tracklet index, point
    index) or None. Short, still and weightless tracklets are left out.

    A Viterbi pass over frames: being in a tracklet earns its point's
    peak - PEAK_BIAS (at least a little; nothing in its own gaps); entering a tracklet after
    its start or leaving it before its end costs CUT_COST each, so whole
    tracklets are taken where they do not compete, and where two overlap
    the ball goes to the stronger one frame by frame instead of the
    longer one taking all (a ball of the next court lying in view through
    a serve no longer hides the served ball). OVERLAP frames at either end
    are free, since a hit frame may sit in both tracklets.
    """
    idx = [k for k, t in enumerate(tracks) if _eligible(t)]
    good = [tracks[k] for k in idx]
    starts: dict[int, list[int]] = {}
    for k, t in enumerate(good):
        starts.setdefault(t.first, []).append(k)
    # a weak point inside a chosen tracklet still belongs to it (the
    # tracklet's weight already paid for it): it earns a little, not less
    gain = [
        dict(zip(t.frames, (max(p - PEAK_BIAS, 0.01) for p in t.peak), strict=True))
        for t in good
    ]
    none = -1

    def leave(o: int, i: int) -> float:
        """Cost of not being in o at frame i after being in it at i - 1."""
        return 0.0 if o == none or good[o].last <= i - 1 + OVERLAP else CUT_COST

    def enter(k: int, i: int) -> float:
        return 0.0 if k == none or i <= good[k].first + OVERLAP else CUT_COST

    score: dict[int, float] = {none: 0.0}
    back: list[dict[int, int]] = []
    for i in range(n_frames):
        # targets: states alive at i; sources: every state of frame i - 1
        live = [k for k in score if k == none or good[k].last >= i]
        live += starts.get(i, [])
        new: dict[int, float] = {}
        bp: dict[int, int] = {}
        for k in live:
            frm, val = k, score.get(k, -np.inf)
            for o, v in score.items():
                if o != k and v - leave(o, i) - enter(k, i) > val:
                    frm, val = o, v - leave(o, i) - enter(k, i)
            new[k] = val + (0.0 if k == none else gain[k].get(i, 0.0))
            bp[k] = frm
        score = new
        back.append(bp)
    out: list[tuple[int, int] | None] = [None] * n_frames
    if not back:
        return out
    pos = [{f: j for j, f in enumerate(t.frames)} for t in good]
    k = max(score, key=lambda k: score[k])
    for i in range(n_frames - 1, -1, -1):
        if k != none and i in pos[k]:
            out[i] = (idx[k], pos[k][i])
        k = back[i][k]
    return out


def ball_track(
    cands: list[list[tuple[float, float, float, float]]],
    fps: float,
    reject: Callable[[Tracklet], bool] | None = None,
) -> list[BallPoint | None]:
    """One ball position (or None) per frame. `reject` drops tracklets
    before the choice (padelcam.ball.flight: balls of another court)."""
    tracks = tracklets(cands, fps)
    if reject is not None:
        tracks = [t for t in tracks if not (_eligible(t) and reject(t))]
    out: list[BallPoint | None] = [None] * len(cands)
    for i, c in enumerate(choose(tracks, len(cands))):
        if c is not None:
            t = tracks[c[0]]
            x, y = t.xy[c[1]]
            out[i] = BallPoint(x, y, "seen", t.id)
    max_fill = round(MAX_FILL_S * fps)
    seen = [i for i, p in enumerate(out) if p is not None]
    for a, b in itertools.pairwise(seen):
        if 1 < b - a <= max_fill:
            pa, pb = out[a], out[b]
            for i in range(a + 1, b):
                w = (i - a) / (b - a)
                out[i] = BallPoint(
                    pa.x + w * (pb.x - pa.x), pa.y + w * (pb.y - pa.y), "filled", -1
                )
    return out
