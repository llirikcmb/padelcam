"""Whether the ball is in play, from the players' poses alone.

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
log-odds that the ball is in play; `segments` turns those into
stretches in play.

The rallies are built on these stretches (padelcam.play.rallies); the ball's
last rules know from them when another court's ball flies while ours is
out of play (padelcam.ball.foreign, through `Play`).
"""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam import trees
from padelcam.files import Player, read_hit_labels, read_players
from padelcam.geometry.court import NET_Y
from padelcam.media.cuts import load as load_cuts
from padelcam.people.pose import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SH,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SH,
    R_WRIST,
    Poses,
)  # fmt: skip

STEP_S = 0.25  # pose samples this far apart
SPEED_S = 1.0  # a player's speed over this span
FAST_MPS = 2.5  # a player this fast is running
NEAR_S, FAR_S = 1.0, 2.0  # the windows before and after a sample
LABEL_LEAD_S = 0.3  # in play from this long before the first labelled hit

THRESHOLD = -1.5  # in play above these log-odds
BRIDGE_S = 0.5  # dips this short do not end a stretch in play
MIN_LEN_S = 1.0  # shorter stretches are dropped


def _angle(a, b, c):
    """The angle at b (degrees) between b->a and b->c."""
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


def features(p: Poses, cuts: Sequence[float] = ()) -> tuple[np.ndarray, list[str]]:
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
    """The features of every sample, without the cut handling of `features`."""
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


def in_play(t: np.ndarray, spans: list[tuple[float, float, bool]]) -> np.ndarray:
    """1 where a labelled rally is on (from just before its first hit)."""
    y = np.zeros(len(t))
    for a, b, _ in spans:
        y[(t >= a - LABEL_LEAD_S) & (t <= b)] = 1
    return y


@dataclass
class Model:
    """The in-play model: trees on the pose features, and the pose step it was trained
    on."""

    features: list[str]
    est: object
    step_s: float

    @classmethod
    def fit(cls, X, y, features, step_s) -> Model:
        return cls(features, trees.classifier().fit(X, y), step_s)

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return trees.log_odds(self.est, X, 1e-3)

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump((self.features, self.est, self.step_s), f)

    @classmethod
    def load(cls, path: Path | str) -> Model:
        with open(path, "rb") as f:
            return cls(*pickle.load(f))


def segments(
    t: np.ndarray,
    log_odds: np.ndarray,
    threshold: float = THRESHOLD,
    bridge: float = BRIDGE_S,
    min_len: float = MIN_LEN_S,
) -> list[tuple[float, float]]:
    """The stretches in play, as (start, end) times: where `log_odds` is
    above `threshold`, dips shorter than `bridge` joined, stretches
    shorter than `min_len` dropped."""
    runs: list[list[float]] = []
    start = None
    for time, in_play in zip(t, log_odds > threshold, strict=True):
        if in_play and start is None:
            start = time
        elif not in_play and start is not None:
            runs.append([start, time])
            start = None
    if start is not None:
        runs.append([start, t[-1]])
    joined: list[list[float]] = []
    for start, end in runs:
        if joined and start - joined[-1][1] <= bridge:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [(start, end) for start, end in joined if end - start >= min_len]


def in_play_log_odds(
    poses: Poses, model: Model, cuts: Sequence[float] = ()
) -> np.ndarray:
    """The in-play model's log-odds at each pose sample."""
    if abs(model.step_s - poses.step_s) > 1e-6:
        raise ValueError(
            f"poses sampled every {poses.step_s} s, the model was trained on "
            f"{model.step_s} s"
        )
    X, names = features(poses, cuts)
    return model.log_odds(X[:, [names.index(n) for n in model.features]])


def train(plan: list[dict]) -> tuple[Model, str]:
    """The in-play model from a plan of {poses, labels[, cuts]} windows,
    and a line of report."""
    Xs, ys, names, steps = [], [], None, set()
    for s in plan:
        p = Poses.load(s["poses"])
        X, names = features(p, load_cuts(s.get("cuts")))
        Xs.append(X)
        ys.append(in_play(p.t, read_hit_labels(s["labels"])[1]))
        steps.add(p.step_s)
    if len(steps) != 1:
        raise ValueError(f"poses sampled at different steps: {sorted(steps)}")
    y = np.concatenate(ys)
    m = Model.fit(np.vstack(Xs), y, names, steps.pop())
    return m, f"{len(plan)} stretches, {len(y)} samples, {100 * y.mean():.0f} % in play"


@dataclass
class Play:
    """What the later stages know about the stretch."""

    stretches: list[tuple[float, float]]  # in play (the in-play model), seconds
    players: dict[int, list[Player]]  # video frame -> our players
    poses: Poses

    @classmethod
    def load(
        cls,
        positions: Path,
        poses: Path,
        model: Path,
        cut_file: Path | None = None,
    ) -> Play:
        """From `padelcam players --positions`, `padelcam poses`, the
        in-play model and `padelcam cuts`."""
        p = Poses.load(poses)
        log_odds = in_play_log_odds(p, Model.load(model), load_cuts(cut_file))
        return cls(segments(p.t, log_odds), read_players(positions), p)
