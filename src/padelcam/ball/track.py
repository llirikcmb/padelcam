"""From per-frame ball candidates to one ball track, offline.

1. Tracklets. Candidates are linked frame to frame by a constant-velocity
   prediction (Hungarian matching, gated): a tracklet is a stretch of
   smooth flight. It breaks where the ball changes direction (a hit, a
   bounce, the glass) or vanishes for more than MAX_GAP_S; that is fine,
   the next tracklet starts there.
2. Choice. There is one ball in play, so each frame has at most one
   tracklet, chosen by one pass over the frames (Viterbi, `choose`): a
   point earns its peak - PEAK_BIAS, so a long confident flight beats a
   flicker; entering or leaving a tracklet in its middle costs CUT_COST,
   so whole tracklets are taken where they do not compete, and where two
   overlap the ball goes to the stronger one frame by frame. Tracklets
   shorter than MIN_POINTS, still ones (a ball lying on the floor, a
   lamp; "still" is an extent under STILL_PX over the whole tracklet)
   and those that weigh nothing (the sum of peak - PEAK_BIAS) are left
   out.
3. Gaps. A gap shorter than MAX_FILL_S is filled only where the ball
   plainly flew through it: a quadratic in time through up to FILL_SIDE
   seen points on each side must fit them within FILL_RMS_PX. A hit, a
   bounce or a switch to another ball in the gap bends the path and
   leaves it empty, since filling it would put the ball where it never
   was. Filled points are marked as such.

The choice never goes straight from one tracklet to another faster than
MAX_JUMP_PX a frame: no ball flies that fast, and such a jump was the
next court's ball, taken while ours was hidden behind a player.
Nor does it go to a faint tracklet (a few weak peaks) that the ball
would have reached across a gap much faster than the tracklet then
moves: a ball that flies does not stop dead in the air. Those were a
shoe or a ball of the next court, behind the far glass, caught the
moment ours went into a hand or behind a racket; they are dropped and
the choice is made again.
"""

from __future__ import annotations

import bisect
import itertools
from collections.abc import Callable, Sequence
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
MAX_JUMP_PX = 300.0  # px per frame at 25 fps; a ball in play flies up to ~270
ARRIVE_S = 1.0  # a switch of tracklets across a gap up to this long is checked:
ARRIVE_RATIO = 2.0  # the ball may cross the gap at most this many times as fast
ARRIVE_PX = 10.0  # (plus this, px per frame at 25 fps) as the new tracklet moves
ARRIVE_W = 1.0  # checked only for a tracklet lighter than this (a few faint peaks)
ARRIVE_ROUNDS = 5  # drop and choose again at most this many times
FILL_SIDE = 4  # seen points each side of a gap the fill is fitted to
FILL_MIN_SIDE = 2  # fewer on a side: the path cannot be checked, no fill
FILL_RMS_PX = 3.0
OVERLAP = 1  # frames at a tracklet's ends that may be cut for free (a hit frame)
CUT_COST = 1.0  # entering or leaving a tracklet in its middle


@dataclass
class Tracklet:
    """A stretch of smooth flight: candidates linked frame to frame."""

    id: int
    frames: list[int] = field(default_factory=list)
    xy: list[tuple[float, float]] = field(default_factory=list)
    peak: list[float] = field(default_factory=list)
    mass: list[float] = field(default_factory=list)  # heatmap blob sums
    contrast: list[float] = field(default_factory=list)  # NaN where unknown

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
    """The ball in one frame of the track."""

    x: float
    y: float
    seen: bool  # True: the detector found it here; False: filled in across a gap
    tracklet: int  # the tracklet it was seen on; -1 where filled in


def tracklets(
    cands: list[list[tuple[float, float, float, float]]], fps: float
) -> list[Tracklet]:
    """Link the candidates into tracklets (see the module text). cands[i]
    holds (x, y, score, peak[, contrast]) of each candidate of frame i."""
    max_gap = max(1, round(MAX_GAP_S * fps))
    first_step = FIRST_STEP_PX * 25.0 / fps
    alive: list[Tracklet] = []
    done: list[Tracklet] = []
    nid = 0
    for i, cs in enumerate(cands):
        still: list[Tracklet] = []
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
                for b, (x, y, *_) in enumerate(cs):
                    d = float(np.hypot(x - px, y - py))
                    if d <= gate:
                        cost[a, b] = d
            rows, cols = linear_sum_assignment(cost)
            for a, b in zip(rows, cols, strict=True):
                if cost[a, b] < 1e9:
                    x, y, m, p = cs[b][:4]
                    alive[a].frames.append(i)
                    alive[a].xy.append((x, y))
                    alive[a].peak.append(p)
                    alive[a].mass.append(m)
                    alive[a].contrast.append(_contrast(cs[b]))
                    taken.add(b)
        for b, c in enumerate(cs):
            if b not in taken:
                x, y, m, p = c[:4]
                alive.append(Tracklet(nid, [i], [(x, y)], [p], [m], [_contrast(c)]))
                nid += 1
    done.extend(alive)
    return sorted(done, key=lambda t: (t.first, t.id))


def _contrast(c: tuple) -> float:
    """The candidate's contrast (padelcam.ball.contrast), NaN if not given."""
    return float(c[4]) if len(c) > 4 and c[4] is not None else float("nan")


def _eligible(t: Tracklet) -> bool:
    """Whether a tracklet can be the ball at all: long enough, moving, weighty."""
    return len(t.frames) >= MIN_POINTS and t.extent >= STILL_PX and t.weight > 0


def choose(
    tracks: list[Tracklet], n_frames: int, fps: float = 25.0
) -> list[tuple[int, int] | None]:
    """Which tracklet is the ball in each frame: (tracklet index, point
    index) or None. Short, still and weightless tracklets are left out.

    A Viterbi pass over frames: being in a tracklet earns its point's
    peak - PEAK_BIAS (at least a little; nothing in its own gaps);
    entering a tracklet after its start or leaving it before its end costs
    CUT_COST each, so whole tracklets are taken where they do not compete, and where two
    overlap the ball goes to the stronger one frame by frame instead of the
    longer one taking all (a ball of the next court lying in view through a
    serve no longer hides the served ball). OVERLAP frames at either end are
    free, since a hit frame may sit in both tracklets. Going straight from
    one tracklet to another faster than MAX_JUMP_PX a frame is not allowed.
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

    fast = MAX_JUMP_PX * 25.0 / fps

    def jump(o: int, k: int, i: int) -> bool:
        """Whether going from o (at i - 1) to k (at i) is faster than a ball."""
        if o == none or k == none:
            return False
        a, b = good[o], good[k]
        ja = bisect.bisect_right(a.frames, i - 1) - 1
        jb = bisect.bisect_left(b.frames, i)
        if ja < 0 or jb >= len(b.frames):
            return False
        (x0, y0), (x1, y1) = a.xy[ja], b.xy[jb]
        return bool(np.hypot(x1 - x0, y1 - y0) > fast * (b.frames[jb] - a.frames[ja]))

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
                if o == k or jump(o, k, i):
                    continue
                if v - leave(o, i) - enter(k, i) > val:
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
    before the choice (padelcam.ball.reject, padelcam.ball.foreign: balls
    of other courts, reflections, balls carried)."""
    tracks = tracklets(cands, fps)
    if reject is not None:
        tracks = [t for t in tracks if not (_eligible(t) and reject(t))]
    picks = choose(tracks, len(cands), fps)
    for _ in range(ARRIVE_ROUNDS):
        bad = _teleports(tracks, picks, fps)
        if not bad:
            break
        tracks = [t for j, t in enumerate(tracks) if j not in bad]
        picks = choose(tracks, len(cands), fps)
    out: list[BallPoint | None] = [None] * len(cands)
    for i, c in enumerate(picks):
        if c is not None:
            t = tracks[c[0]]
            x, y = t.xy[c[1]]
            out[i] = BallPoint(x, y, True, t.id)
    _fill(out, round(MAX_FILL_S * fps))
    return out


def _speed(t: Tracklet) -> float:
    """The tracklet's median speed, px per frame."""
    f = np.asarray(t.frames, float)
    xy = np.asarray(t.xy, float)
    return float(np.median(np.hypot(*np.diff(xy, axis=0).T) / np.diff(f)))


def _teleports(
    tracks: list[Tracklet], picks: list[tuple[int, int] | None], fps: float
) -> set[int]:
    """Faint chosen tracklets (under ARRIVE_W) that the ball, last seen up
    to ARRIVE_S before on another tracklet, would have reached much faster
    than they then move (ARRIVE_RATIO, ARRIVE_PX)."""
    near = round(ARRIVE_S * fps)
    slack = ARRIVE_PX * 25.0 / fps
    out = set()
    prev: tuple[int, int, float, float] | None = None  # frame, tracklet, x, y
    # of the last chosen point
    for i, c in enumerate(picks):
        if c is None:
            continue
        t = tracks[c[0]]
        x, y = t.xy[c[1]]
        switch = prev is not None and prev[1] != c[0] and i - prev[0] <= near
        if switch and prev is not None and t.weight < ARRIVE_W:
            fast = np.hypot(x - prev[2], y - prev[3]) / (i - prev[0])
            if fast > ARRIVE_RATIO * _speed(t) + slack:
                out.add(c[0])
        prev = (i, c[0], x, y)
    return out


def at(track: Sequence[BallPoint | None], k: int) -> BallPoint:
    """track[k], where the caller knows the ball is (a seen or filled
    point it found before)."""
    p = track[k]
    if p is None:
        raise ValueError(f"no ball at {k}")
    return p


def xy_at(track: Sequence[BallPoint | None], ks) -> np.ndarray:
    """(n, 2) positions of the ball at the indices ks (see `at`)."""
    return np.array([(at(track, k).x, at(track, k).y) for k in ks])


def _fill(out: list[BallPoint | None], max_fill: int) -> None:
    """Fill in short gaps where one smooth arc runs through the points
    either side (see the module text)."""
    seen = [i for i, p in enumerate(out) if p is not None]
    for k, (a, b) in enumerate(itertools.pairwise(seen)):
        if not 1 < b - a <= max_fill:
            continue
        # the run of seen points on each side, no gap longer than this one
        left = [a]
        for j in range(k - 1, -1, -1):
            if len(left) == FILL_SIDE or left[-1] - seen[j] > max_fill:
                break
            left.append(seen[j])
        right = [b]
        for j in range(k + 2, len(seen)):
            if len(right) == FILL_SIDE or seen[j] - right[-1] > max_fill:
                break
            right.append(seen[j])
        if min(len(left), len(right)) < FILL_MIN_SIDE:
            continue
        t = np.array(left[::-1] + right, float)
        xy = xy_at(out, t.astype(int))
        coef = np.polyfit(t - a, xy, 2)  # (3, 2): x and y at once
        fit = np.stack([np.polyval(coef[:, d], t - a) for d in (0, 1)], axis=1)
        if np.sqrt(np.mean(np.sum((fit - xy) ** 2, axis=1))) > FILL_RMS_PX:
            continue
        for i in range(a + 1, b):
            x, y = (np.polyval(coef[:, d], i - a) for d in (0, 1))
            out[i] = BallPoint(float(x), float(y), False, -1)
