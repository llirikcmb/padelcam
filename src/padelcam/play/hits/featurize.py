"""The feature vector of each hit candidate.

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
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

from padelcam.ball.events import GAP, Event
from padelcam.ball.track import BallPoint
from padelcam.files import Player
from padelcam.geometry.court import NET_Y
from padelcam.media.video import frames_at
from padelcam.people import pose
from padelcam.people.pose import SHOULDERS, WRISTS
from padelcam.play.hits.who import UNSEEN, HitCandidate, serving

DRIBBLE_S = 1.2  # a pre-serve bounce this long before
VERTICAL = 0.3  # |vx| / |v| at most, for a vertical bounce
SLOPE_S = 0.25  # window for approach / recede rates
FORMATION_S = 0.6
SWING_S = 0.1  # the pose is read this long before and after the event too
STEPS = (-1, 0, 1)
KEY_CONF = 0.3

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
    "approach",  # distance to the upper body, box heights / s, before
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
    """Change of the ball's distance to the player's upper body (the box
    centre across, 0.35 of the way down), box heights per second, over
    SLOPE_S on one side of k (0 if too few points)."""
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


def _formation(positions, frames, k, name, fps) -> float:
    """Share of the frames in the last FORMATION_S before k with the players in serve
    formation for `name`."""
    ks = range(max(0, k - round(FORMATION_S * fps)), k + 1)
    return float(np.mean([serving(positions.get(frames[j], []), name) for j in ks]))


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
