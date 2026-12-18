"""Rallies: when the ball is in play, and where each rally starts and ends.

Between points the players relax: they walk, stand upright, turn away,
pass balls into each other's hands. In a rally they crouch, raise the
racket, follow the ball and run after it. So the pose of all four
players, a few times a second, says whether the ball is in play; it
needs neither the ball nor the sound. Turning away from the net is not
a rule: a player who goes back for a ball off the back glass does it in
play too; the model learns how much each sign counts.

Per sample, for each player: posture from the pose model's key points
(nose seen, facing the net, shoulder width, knee bend, hands raised,
stance width) and from the positions (speed, distance from the net).
These are pooled over the four (mean, min, max) and averaged over the
second or two before and after, so that a change (the players stop
and straighten up) shows. Gradient-boosted trees turn them into the
log-odds that the ball is in play.

A rally is a stretch in play (short dips bridged, short stretches
dropped) with the hits found in it and just before it: it starts at
its first hit and ends a little after its last one, or where the ball
falls at the net and stays there. Edited uploads jump from the end of
one point to the next serve: an edit cut ends a rally and the pose
windows stop at it. Hits outside every rally are balls
knocked about between points and are dropped.

Except a lone serve: a fault into the net or out ends the point before
the players move, so no stretch is in play. A hit from the serve
formation that no rally took is a one-serve rally when the ball flies
off like a serve. Before serving, players bounce the ball off the
floor with the hand or the racket: it stays at the player, below the
elbows. A served ball leaves fast: from the far server it is soon
several of the player's heights away in the picture; from the near
one it flies away from the camera and so mostly up in the picture,
above the head. Only the unbroken path from the hit counts: after a
bounce the track can jump to a reflection or a ball on the next
court.
"""

from __future__ import annotations

import csv
import itertools
import json
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam.hits import RALLY_GAP_S, Candidate
from padelcam.serves import NET_Y

PLAYERS = ("P1", "P2", "P3", "P4")
# COCO key points
NOSE, L_SH, R_SH, L_HIP, R_HIP = 0, 5, 6, 11, 12
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_WRIST, R_WRIST = 13, 14, 15, 16, 9, 10
L_ELBOW, R_ELBOW = 7, 8

STEP_S = 0.25  # pose samples this far apart
SPEED_S = 1.0  # a player's speed over this span
FAST_MPS = 2.5  # a player this fast is running
NEAR_S, FAR_S = 1.0, 2.0  # the windows before and after a sample
LABEL_LEAD_S = 0.3  # in play from this long before the first labelled hit

THRESHOLD = -1.5  # in play above these log-odds
BRIDGE_S = 0.5  # dips this short do not end a stretch in play
MIN_LEN_S = 1.0  # shorter stretches are dropped
LEAD_S = 2.0  # hits this long before a stretch belong to it
TAIL_S = 1.1  # a rally ends this long after its last hit
# the ball meets the net: a break in its path this near the net line,
# with every point after it for NET_SETTLE_S this near too (or none)
NET_BAND_M = 0.7
NET_STAY_M = 1.5
NET_SETTLE_S = 0.5
NET_EARLY_S = 0.2  # the end is put this long before it
END_TOL_S = 2.5  # a start or end this close to the labelled one is right
# a lone serve (see the module text)
SERVE_REACH = 3.0  # far server: box heights the ball gets from the box centre
SERVE_RISE = 0.3  # near server: box heights the ball rises above the elbows
SERVE_FROM_S, SERVE_TO_S = 0.3, 1.0  # the reach is taken over this, the rise to the end
SERVE_STEP = 0.45  # the path breaks at a step over this many box heights a frame
SERVE_JUMP = 0.9  # or over this many at all
SERVE_CLEAR_S = 3.0  # not this soon before a rally (its own serve's lead-up)


@dataclass
class Poses:
    """Every player's pose, sampled through a stretch of video."""

    t: np.ndarray  # (n,) seconds
    frame: np.ndarray  # (n,)
    K: np.ndarray  # (n, 4, 17, 3) key points: x, y (frame pixels), confidence
    B: np.ndarray  # (n, 4, 4) boxes
    XY: np.ndarray  # (n, 4, 2) court metres
    step_s: float

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path, t=self.t, frame=self.frame, K=self.K, B=self.B, XY=self.XY,
            step_s=self.step_s,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path | str) -> Poses:
        d = np.load(path)
        return cls(d["t"], d["frame"], d["K"], d["B"], d["XY"], float(d["step_s"]))


def poses(
    positions: Path | str,
    video: Path | str,
    model_path: Path | str,
    step_s: float = STEP_S,
) -> Poses:
    """Pose every player every step_s through the positions' stretch."""
    from ultralytics import YOLO

    from padelcam.hits import _crop_pose, _frames

    with open(positions) as f:
        rows = [r for r in map(json.loads, f) if "players" in r]
    times = np.array([r["t"] for r in rows])
    grid = np.arange(times[0], times[-1], step_s) if len(rows) else np.zeros(0)
    picks = np.clip(np.searchsorted(times, grid), 0, max(len(rows) - 1, 0))
    picks = [
        int(i - 1) if i > 0 and abs(times[i - 1] - g) <= abs(times[i] - g) else int(i)
        for i, g in zip(picks, grid, strict=True)
    ]
    n = len(picks)
    K = np.full((n, 4, 17, 3), np.nan, np.float32)
    B = np.full((n, 4, 4), np.nan, np.float32)
    XY = np.full((n, 4, 2), np.nan, np.float32)
    want: dict[int, list[int]] = {}
    for j, i in enumerate(picks):
        want.setdefault(rows[i]["frame"], []).append(j)
    model = YOLO(str(model_path))
    for frame, im in _frames(video, sorted(want)):
        for j in want[frame]:
            players = rows[picks[j]]["players"]
            for p, name in enumerate(PLAYERS):
                pl = players.get(name)
                if not pl:
                    continue
                B[j, p] = pl["box"]
                XY[j, p] = pl["xy_m"]
                kp = _crop_pose(model, im, tuple(pl["box"]))
                if kp is not None:
                    K[j, p] = kp
    return Poses(
        times[picks] if n else np.zeros(0),
        np.array([rows[i]["frame"] for i in picks], int),
        K,
        B,
        XY,
        step_s,
    )


def _angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (
        np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9
    )
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def player_signs(p: Poses) -> dict[str, np.ndarray]:
    """(n, 4) per sign: each player's posture and motion."""
    K, B, XY = p.K, p.B, p.XY
    h = B[..., 3] - B[..., 1]
    nose = np.nan_to_num(K[..., NOSE, 2])
    near = XY[..., 1] > NET_Y  # the camera's half: its players face it
    knee = np.minimum(
        _angle(K[..., L_HIP, :2], K[..., L_KNEE, :2], K[..., L_ANKLE, :2]),
        _angle(K[..., R_HIP, :2], K[..., R_KNEE, :2], K[..., R_ANKLE, :2]),
    )
    hip_y = (K[..., L_HIP, 1] + K[..., R_HIP, 1]) / 2
    q = max(1, round(SPEED_S / 2 / p.step_s))
    speed = np.full(XY.shape[:2], np.nan)
    if len(XY) > 2 * q:
        speed[q:-q] = np.linalg.norm(XY[2 * q :] - XY[: -2 * q], axis=-1) / (
            2 * q * p.step_s
        )
    return {
        "nose": nose,
        "face_net": np.where(near, 1 - nose, nose),
        "shoulders": np.abs(K[..., L_SH, 0] - K[..., R_SH, 0]) / h,
        "knee": knee,
        "hands_up": (hip_y - np.minimum(K[..., L_WRIST, 1], K[..., R_WRIST, 1])) / h,
        "stance": np.abs(K[..., L_ANKLE, 0] - K[..., R_ANKLE, 0]) / h,
        "speed": speed,
        "depth": np.abs(XY[..., 1] - NET_Y),
    }


def window(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Mean of the finite a[i + lo .. i + hi] for each i (nan if none)."""
    n = len(a)
    c = np.r_[0, np.cumsum(np.nan_to_num(a))]
    m = np.r_[0, np.cumsum(np.isfinite(a))]
    i = np.arange(n)
    x, y = np.clip(i + lo, 0, n), np.clip(i + hi + 1, 0, n)
    cnt = np.where(y > x, m[y] - m[x], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (c[y] - c[x]) / np.maximum(cnt, 1), np.nan)


def features(p: Poses, cuts: list[float] = ()) -> tuple[np.ndarray, list[str]]:
    """(n, features) and their names: the signs pooled over the players
    and averaged over windows before and after each sample. No window or
    speed reaches across an edit cut."""
    if len(cuts):
        parts = np.split(np.arange(len(p.t)), np.searchsorted(p.t, sorted(cuts)))
        out = [
            _features(Poses(p.t[i], p.frame[i], p.K[i], p.B[i], p.XY[i], p.step_s))
            for i in parts
        ]
        return np.vstack([X for X, _ in out]), out[0][1]
    return _features(p)


def _features(p: Poses) -> tuple[np.ndarray, list[str]]:
    w1 = max(1, round(NEAR_S / p.step_s))
    w2 = max(1, round(FAR_S / p.step_s))
    spans = (("now", 0, 0), ("past1", -w1, -1), ("past2", -w2, -1),
             ("next1", 1, w1), ("next2", 1, w2))  # fmt: skip
    signs = player_signs(p)
    cols, names = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, v in signs.items():
            for agg, f in (
                ("mean", np.nanmean),
                ("max", np.nanmax),
                ("min", np.nanmin),
            ):
                a = f(v, axis=1) if len(v) else np.zeros(0)
                for nm, lo, hi in spans:
                    cols.append(window(a, lo, hi))
                    names.append(f"{k}_{agg}_{nm}")
                cols.append(window(a, 1, w1) - window(a, -w1, -1))
                names.append(f"{k}_{agg}_change")
    fast = (np.nan_to_num(signs["speed"]) > FAST_MPS).sum(1).astype(float)
    for nm, lo, hi in (("past2", -w2, 0), ("next2", 0, w2)):
        cols.append(window(fast, lo, hi))
        names.append(f"fast_{nm}")
    return np.column_stack(cols) if len(p.t) else np.zeros((0, len(names))), names


def label_spans(path: Path | str) -> list[tuple[float, float, bool]]:
    """tools/hit_labeler.py output: (first hit, end, closed) of each
    rally; one the labels leave open ends a second after its last hit."""
    out, first, last = [], None, None
    with open(path) as f:
        for r in csv.DictReader(f):
            t = float(r["t"])
            if r["kind"] == "hit":
                first = t if first is None else first
                last = t
            elif first is not None:
                out.append((first, t, True))
                first = None
    if first is not None:
        out.append((first, last + 1.0, False))
    return out


def in_play(t: np.ndarray, spans: list[tuple[float, float, bool]]) -> np.ndarray:
    """1 where a labelled rally is on (from just before its first hit)."""
    y = np.zeros(len(t))
    for a, b, _ in spans:
        y[(t >= a - LABEL_LEAD_S) & (t <= b)] = 1
    return y


def _estimator():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=200,
        l2_regularization=1.0,
        min_samples_leaf=20,
        random_state=0,
    )


@dataclass
class Model:
    features: list[str]
    est: object
    step_s: float

    @classmethod
    def fit(cls, X, y, features, step_s) -> Model:
        return cls(features, _estimator().fit(X, y), step_s)

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        p = np.clip(self.est.predict_proba(X)[:, 1], 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump((self.features, self.est, self.step_s), f)

    @classmethod
    def load(cls, path: Path | str) -> Model:
        with open(path, "rb") as f:
            return cls(*pickle.load(f))


def net_stops(track, times, ground, fps: float) -> list[float]:
    """Times the ball meets the net and stays there: a break in its path
    within NET_BAND_M of the net line, over the court, with every point
    of the next NET_SETTLE_S within NET_STAY_M of it (or none: it fell).
    `ground(xy_px)` maps image pixels to court metres."""
    from padelcam.ball.events import events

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


def segments(
    t: np.ndarray,
    lo: np.ndarray,
    threshold: float = THRESHOLD,
    bridge: float = BRIDGE_S,
    min_len: float = MIN_LEN_S,
) -> list[tuple[float, float]]:
    """Stretches with lo above threshold, dips under `bridge` joined,
    those shorter than `min_len` dropped."""
    runs: list[list[float]] = []
    start = None
    for x, on in zip(t, lo > threshold, strict=True):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append([start, x])
            start = None
    if start is not None:
        runs.append([start, t[-1]])
    joined: list[list[float]] = []
    for a, b in runs:
        if joined and a - joined[-1][1] <= bridge:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    return [(a, b) for a, b in joined if b - a >= min_len]


@dataclass
class Rally:
    start: float
    end: float
    hits: list[Candidate]
    end_by: str  # "net", "last hit" or "serve"


def assemble(
    chosen: list[Candidate],
    t: np.ndarray,
    lo: np.ndarray,
    stops: list[float] = (),
    cuts: list[float] = (),
) -> list[Rally]:
    """Rallies from the hits and the in-play log-odds (see the module
    text). An edit cut ends a rally: no rally, and no lead-in, reaches
    across one."""
    cuts = sorted(cuts)
    out = []
    taken: set[int] = set()
    for a0, b0 in segments(t, lo):
        edges = [a0, *(c for c in cuts if a0 < c < b0), b0]
        for a, b in itertools.pairwise(edges):
            if b - a < MIN_LEN_S:
                continue
            lead = max([a - LEAD_S, *(c for c in cuts if c <= a + 1e-6)])
            r = [c for c in chosen if lead <= c.t <= b and id(c) not in taken]
            if not r:
                continue
            end, by = r[-1].t + TAIL_S, "last hit"
            for j, h in enumerate(r):
                nxt = r[j + 1].t if j + 1 < len(r) else h.t + RALLY_GAP_S
                s = next((x for x in stops if h.t + 0.1 < x < nxt), None)
                if s is not None:
                    r, end, by = r[: j + 1], max(s - NET_EARLY_S, h.t), "net"
                    break
            end = min([end, *(c for c in cuts if c > r[-1].t)])
            taken.update(map(id, r))
            out.append(Rally(r[0].t, end, r, by))
    return out


def serve_flight(c: Candidate, track, times) -> tuple[float, float]:
    """How the ball leaves `c`'s hitter, in heights of the hitter's box:
    its farthest point from the box centre SERVE_FROM_S to SERVE_TO_S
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
        if times[k] > t0 + SERVE_TO_S:
            break
        q = track[k]
        if q is None or q.kind != "seen":
            continue
        if times[k] > t0 + SERVE_FROM_S:
            reach = max(reach, float(np.hypot(q.x - cx, q.y - cy)) / h)
        jump = np.hypot(q.x - px, q.y - py) > min(SERVE_STEP * (k - pk), SERVE_JUMP) * h
        broken = broken or jump
        if not broken:
            top = q.y if top is None else min(top, q.y)
            px, py, pk = q.x, q.y, k
    if top is None:
        return reach, -9.0
    kp = c.pose.get(c.hitter.name, {}).get(0, (None,))[0]
    elbows = np.zeros((0, 3)) if kp is None else kp[[L_ELBOW, R_ELBOW]]
    elbows = elbows[elbows[:, 2] > 0.3]
    ref = elbows[:, 1].mean() if len(elbows) else y0 + 0.3 * h
    return reach, float(ref - top) / h


def served(c: Candidate) -> bool:
    """Whether `c`'s ball flew off like a serve (see the module text):
    by `serve_reach` and `serve_rise`, which `padelcam hit-candidates`
    stores with the candidate's features."""
    f = c.features
    if c.hitter.near:
        return f.get("serve_rise", -9.0) > SERVE_RISE
    return f.get("serve_reach", -9.0) > SERVE_REACH


def lone_serves(
    found: list[Rally],
    chosen: list[Candidate],
    stops: list[float] = (),
    cuts: list[float] = (),
    serve=served,
) -> list[Rally]:
    """`found` with a one-serve rally for each hit from the serve
    formation that no rally took, is not just before or in one, and
    `serve(c)` (the ball flies off like a serve)."""
    taken = {id(c) for r in found for c in r.hits}
    out = list(found)
    for c in chosen:
        if (
            id(c) in taken
            or c.hitter is None
            or c.features.get("formation", 0.0) < 0.5
            or any(r.start - SERVE_CLEAR_S <= c.t <= r.end + 0.5 for r in out)
            or not serve(c)
        ):
            continue
        s = next((x for x in stops if c.t + 0.1 < x < c.t + RALLY_GAP_S), None)
        end, by = (
            (max(s - NET_EARLY_S, c.t), "net")
            if s is not None
            else (c.t + TAIL_S, "serve")
        )
        end = min([end, *(x for x in cuts if x > c.t)])
        out.append(Rally(c.t, end, [c], by))
    return sorted(out, key=lambda r: r.start)


def truth(path: Path | str, t0: float, t1: float) -> list[tuple[float, float, bool]]:
    """Labelled rallies as (start, end, cut): cut where the stretch
    from t0 to t1 holds only part of it."""
    return [
        (a, b, a - t0 < 0.5 or b > t1 - 0.2 or not closed)
        for a, b, closed in label_spans(path)
    ]


@dataclass
class Score:
    found: int
    labelled: int
    judged: int  # labelled rallies wholly in the stretch that were found
    missed: int
    start_ok: int
    end_ok: int


def score(rallies: list[Rally], labelled: list[tuple[float, float, bool]]) -> Score:
    """Each labelled rally against the found one that overlaps it most."""
    judged = missed = start_ok = end_ok = 0
    for a, b, cut in labelled:
        over = [(min(b, r.end) - max(a, r.start), r) for r in rallies]
        over = [(o, r) for o, r in over if o > 0]
        if not over:
            missed += not cut
            continue
        if cut:
            continue
        r = max(over, key=lambda x: x[0])[1]
        judged += 1
        start_ok += abs(r.start - a) <= END_TOL_S
        end_ok += abs(r.end - b) <= END_TOL_S
    return Score(len(rallies), len(labelled), judged, missed, start_ok, end_ok)
