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
falls at the net and stays there, or where a player catches it (see
padelcam.catches). A fault into the net and the next serve can fall in
one stretch in play: a serve after a ball left at the net or caught
starts the next rally; the touches of the dead ball before it are
dropped. Edited uploads jump from the end of
one point to the next serve: an edit cut ends a rally and the pose
windows stop at it. Hits outside every rally are balls
knocked about between points and are dropped.

A rally opens with a serve, and before a serve the server stands behind
their service line (the rules) and the receivers deep on the other half
(the custom; the server's partner may stand anywhere, and does). So the
hits of a rally before the first one with such a server seen in the
OPEN_LOOK_S before it are balls passed across between points (one
player turned away, the "server" in the middle of the service box), and
a rally without one is dropped. Who hit is not asked: the hitter is
sometimes the wrong one of two players near the ball, and the stance
holds well into many rallies. Where it cannot be seen (the first
seconds of the poses, or after an edit cut) any hit may open a rally.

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
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam import trees
from padelcam.court import NET_Y
from padelcam.cuts import load as load_cuts
from padelcam.hits import RALLY_GAP_S, HitCandidate, load_labels
from padelcam.pose import (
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
from padelcam.serves import RECEIVER_DEPTH_M, SERVER_DEPTH_M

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
NET_EARLY_S = 0.2  # the end is put this long before it
CATCH_S = 0.15  # a "hit" this soon before a catch is the catch itself
END_TOL_S = 2.5  # a start or end this close to the labelled one is right
# a lone serve (see the module text)
SERVE_REACH = 3.0  # far server: box heights the ball gets from the box centre
SERVE_RISE = 0.3  # near server: box heights the ball rises above the elbows
SERVE_CLEAR_S = 3.0  # not this soon before a rally (its own serve's lead-up)

OPEN_LOOK_S = 2.0  # a rally's first hit: a server (see servers) this long before

# Rally.end_by, how the end was found (kept in rallies.csv)
BY_NET = "net"  # the ball stopped at the net
BY_CATCH = "catch"  # a player caught the ball
BY_LAST_HIT = "last hit"  # TAIL_S after the last hit
BY_SERVE = "serve"  # a lone serve (a fault): TAIL_S after it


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


@dataclass
class Rally:
    """One rally: when it starts and ends, its hits, and how its end was found."""

    start: float
    end: float
    hits: list[HitCandidate]
    end_by: str  # BY_NET, BY_CATCH, BY_LAST_HIT or BY_SERVE


def assemble(
    chosen: list[HitCandidate],
    t: np.ndarray,
    log_odds: np.ndarray,
    stops: list[float] = (),
    cuts: list[float] = (),
    catches: list[float] = (),
) -> list[Rally]:
    """The rallies, from the hits and the in-play log-odds at times `t`:
    each stretch in play with the hits in it and up to LEAD_S before it,
    ending TAIL_S after its last hit, where the ball stops at the net
    (`stops`) or where it is caught (`catches`). An edit cut (`cuts`) ends a rally: no rally, and no
    lead-in, reaches across one. See the module text."""
    cuts = sorted(cuts)
    out = []
    taken: set[int] = set()  # ids of hits already in a rally
    for stretch_start, stretch_end in segments(t, log_odds):
        inner_cuts = [c for c in cuts if stretch_start < c < stretch_end]
        edges = [stretch_start, *inner_cuts, stretch_end]
        for start, end in itertools.pairwise(edges):
            if end - start < MIN_LEN_S:
                continue
            lead = max([start - LEAD_S, *(c for c in cuts if c <= start + 1e-6)])
            rest = [h for h in chosen if lead <= h.t <= end and id(h) not in taken]
            while rest:  # a dead ball ends a rally; a serve may follow
                hits, rest = _until_dead(rest, stops, catches)
                dead = _dead_ball(hits[-1], rest, stops, catches)
                # touches of the dead ball until the next serve
                rest = list(itertools.dropwhile(lambda h: not serves(h), rest))
                if dead is None:
                    rally_end, end_by = hits[-1].t + TAIL_S, BY_LAST_HIT
                else:  # at the net or in a hand after the last hit
                    rally_end, end_by = dead
                rally_end = min([rally_end, *(c for c in cuts if c > hits[-1].t)])
                taken.update(map(id, hits))
                if end_by == BY_CATCH and len(hits) == 1 and not serves(hits[0]):
                    continue  # one touch and caught: a ball passed between points
                out.append(Rally(hits[0].t, rally_end, hits, end_by))
    return out


def servers(poses: Poses) -> np.ndarray:
    """(n, 4) bool: which player stands as a server in each pose sample:
    behind their service line, with the receivers in view and all deep on
    the other half. Where the partner stands the rules leave free, so it is
    not asked (padelcam.hits.serving asks it: the partner at the net)."""
    y = poses.XY[..., 1]
    seen = ~np.isnan(y)
    near = y > NET_Y
    depth = np.abs(y - NET_Y)
    out = np.zeros(y.shape, bool)
    for i in range(len(y)):
        for p in range(y.shape[1]):
            if not seen[i, p] or depth[i, p] < SERVER_DEPTH_M:
                continue
            rcv = seen[i] & (near[i] != near[i, p])
            out[i, p] = rcv.any() and bool(np.all(depth[i, rcv] >= RECEIVER_DEPTH_M))
    return out


def opens(hit: HitCandidate, t: np.ndarray, srv: np.ndarray, cuts=()) -> bool:
    """Whether `hit` may be a rally's first: someone stood as a server
    (`srv`, from `servers`, at pose times `t`) within OPEN_LOOK_S before
    it, or that could not be seen: too near the start of the poses or an
    edit cut."""
    t0 = max([t[0] if len(t) else hit.t, *(c for c in cuts if c <= hit.t)])
    win = (t >= hit.t - OPEN_LOOK_S) & (t <= hit.t + 0.1)
    return hit.t - t0 < OPEN_LOOK_S or not win.any() or bool(srv[win].any())


def _dead_ball(
    hit: HitCandidate,
    rest: list[HitCandidate],
    stops: list[float],
    catches: list[float] = (),
) -> tuple[float, str] | None:
    """Where the rally ends if the ball goes dead after `hit`, before the
    next hit (the first of `rest`): NET_EARLY_S before it stops at the net,
    or where it is caught, and how (BY_NET, BY_CATCH). A catch is taken up
    to CATCH_S after the next hit: that "hit" is the catch itself."""
    next_t = rest[0].t if rest else hit.t + RALLY_GAP_S
    found = [(s - NET_EARLY_S, BY_NET) for s in stops if hit.t + 0.1 < s < next_t]
    found += [(c, BY_CATCH) for c in catches if hit.t + 0.1 < c < next_t + CATCH_S]
    if not found:
        return None
    end, by = min(found)
    return max(end, hit.t), by


def _until_dead(
    hits: list[HitCandidate], stops: list[float], catches: list[float] = ()
) -> tuple[list[HitCandidate], list[HitCandidate]]:
    """`hits` split after the first one the ball goes dead after (stops at
    the net or is caught): the hits of one rally, and those after it (a
    stretch in play can hold a fault into the net and the next serve)."""
    for j, hit in enumerate(hits):
        if _dead_ball(hit, hits[j + 1 :], stops, catches) is not None:
            return hits[: j + 1], hits[j + 1 :]
    return hits, []


def served(c: HitCandidate) -> bool:
    """Whether `c`'s ball flew off like a serve (see the module text):
    by `serve_reach` and `serve_rise`, which `padelcam hit-candidates`
    stores with the candidate's features."""
    f = c.features
    if c.hitter.near:
        return f.get("serve_rise", -9.0) > SERVE_RISE
    return f.get("serve_reach", -9.0) > SERVE_REACH


def serves(c: HitCandidate, serve=served) -> bool:
    """Whether `c` is a serve: hit from the serve formation, and the ball
    flew off like a serve (`serve`)."""
    return c.hitter is not None and c.features.get("formation", 0.0) >= 0.5 and serve(c)


def lone_serves(
    found: list[Rally],
    chosen: list[HitCandidate],
    stops: list[float] = (),
    cuts: list[float] = (),
    serve=served,
    catches: list[float] = (),
) -> list[Rally]:
    """`found` and a rally of one serve (a fault) for each hit that no
    rally took, comes from the serve formation, is not just before or in
    a rally, and `serve(hit)` says flew off like a serve."""
    taken = {id(h) for r in found for h in r.hits}
    out = list(found)
    for hit in chosen:
        if (
            id(hit) in taken
            or any(r.start - SERVE_CLEAR_S <= hit.t <= r.end + 0.5 for r in out)
            or not serves(hit, serve)
        ):
            continue
        end, end_by = _dead_ball(hit, [], stops, catches) or (hit.t + TAIL_S, BY_SERVE)
        end = min([end, *(c for c in cuts if c > hit.t)])
        out.append(Rally(hit.t, end, [hit], end_by))
    return sorted(out, key=lambda r: r.start)


def truth(path: Path | str, t0: float, t1: float) -> list[tuple[float, float, bool]]:
    """Labelled rallies as (start, end, cut): cut where the stretch
    from t0 to t1 holds only part of it."""
    return [
        (a, b, a - t0 < 0.5 or b > t1 - 0.2 or not closed)
        for a, b, closed in load_labels(path)[1]
    ]


@dataclass
class Score:
    """Found rallies against labelled ones (see `score`)."""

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


def find(
    chosen: list[HitCandidate],
    poses: Poses,
    model: Model,
    stops: list[float] = (),
    cuts: list[float] = (),
    catches: list[float] = (),
) -> list[Rally]:
    """The rallies, from the decoded hits, the players' poses, the in-play
    model, the net stops, the edit cuts and the catches (see the module
    text)."""
    log_odds = in_play_log_odds(poses, model, cuts)
    found = assemble(chosen, poses.t, log_odds, stops, cuts, catches)
    return apart(
        lone_serves(
            after_serve(found, poses, cuts), chosen, stops, cuts, catches=catches
        )
    )


def in_play_log_odds(poses: Poses, model: Model, cuts: list[float] = ()) -> np.ndarray:
    """The in-play model's log-odds at each pose sample."""
    if abs(model.step_s - poses.step_s) > 1e-6:
        raise ValueError(
            f"poses sampled every {poses.step_s} s, the model was trained on "
            f"{model.step_s} s"
        )
    X, names = features(poses, cuts)
    return model.log_odds(X[:, [names.index(n) for n in model.features]])


def after_serve(
    found: list[Rally], poses: Poses, cuts: list[float] = ()
) -> list[Rally]:
    """`found` from the first hit of each that `opens` a rally; a rally with
    none is dropped (balls passed about between points)."""
    srv = servers(poses)
    out = []
    for r in found:
        hits = list(
            itertools.dropwhile(lambda h: not opens(h, poses.t, srv, cuts), r.hits)
        )
        if hits:
            r.hits, r.start = hits, hits[0].t
            out.append(r)
    return out


def apart(rallies: list[Rally]) -> list[Rally]:
    """`rallies` (in time order) with each ending by the time the next
    starts: a rally of balls knocked about after a point may run into the
    next one."""
    for r, nxt in itertools.pairwise(rallies):
        r.end = min(r.end, nxt.start)
    return rallies


def train(plan: list[dict]) -> tuple[Model, str]:
    """The in-play model from a plan of {poses, labels[, cuts]} windows,
    and a line of report."""
    Xs, ys, names, steps = [], [], None, set()
    for s in plan:
        p = Poses.load(s["poses"])
        X, names = features(p, load_cuts(s.get("cuts")))
        Xs.append(X)
        ys.append(in_play(p.t, load_labels(s["labels"])[1]))
        steps.add(p.step_s)
    if len(steps) != 1:
        raise ValueError(f"poses sampled at different steps: {sorted(steps)}")
    y = np.concatenate(ys)
    m = Model.fit(np.vstack(Xs), y, names, steps.pop())
    return m, f"{len(plan)} stretches, {len(y)} samples, {100 * y.mean():.0f} % in play"


def write_csv(path: Path | str, found: list[Rally]) -> None:
    """The rallies, one row each, numbered from 1."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rally", "start", "end", "end_by", "hits"])
        for i, r in enumerate(found, 1):
            w.writerow([i, f"{r.start:.3f}", f"{r.end:.3f}", r.end_by, len(r.hits)])
