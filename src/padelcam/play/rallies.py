"""Rallies: where each rally starts and ends, and its hits.

Whether the ball is in play comes from the players' poses
(padelcam.people.inplay).

A rally is a stretch in play (short dips bridged, short stretches
dropped) with the hits found in it and just before it: it starts at
its first hit and ends a little after its last one, or where the ball
falls at the net and stays there, or where a player catches it (see
padelcam.play.catches). A fault into the net and the next serve can fall in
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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam.files import read_hit_labels
from padelcam.geometry.court import NET_Y
from padelcam.people.inplay import MIN_LEN_S, Model, in_play_log_odds, segments
from padelcam.people.pose import Poses
from padelcam.people.serves import RECEIVER_DEPTH_M, SERVER_DEPTH_M
from padelcam.play.hits import RALLY_GAP_S, HitCandidate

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
    stops: Sequence[float] = (),
    cuts: Sequence[float] = (),
    catches: Sequence[float] = (),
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
    not asked (padelcam.play.hits.serving asks it: the partner at the net)."""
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
    stops: Sequence[float],
    catches: Sequence[float] = (),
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
    hits: list[HitCandidate], stops: Sequence[float], catches: Sequence[float] = ()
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
    if c.player().near:
        return f.get("serve_rise", -9.0) > SERVE_RISE
    return f.get("serve_reach", -9.0) > SERVE_REACH


def serves(c: HitCandidate, serve=served) -> bool:
    """Whether `c` is a serve: hit from the serve formation, and the ball
    flew off like a serve (`serve`)."""
    return c.hitter is not None and c.features.get("formation", 0.0) >= 0.5 and serve(c)


def lone_serves(
    found: list[Rally],
    chosen: list[HitCandidate],
    stops: Sequence[float] = (),
    cuts: Sequence[float] = (),
    serve=served,
    catches: Sequence[float] = (),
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
        for a, b, closed in read_hit_labels(path)[1]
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
    stops: Sequence[float] = (),
    cuts: Sequence[float] = (),
    catches: Sequence[float] = (),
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


def after_serve(
    found: list[Rally], poses: Poses, cuts: Sequence[float] = ()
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


def write_csv(path: Path | str, found: list[Rally]) -> None:
    """The rallies, one row each, numbered from 1."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rally", "start", "end", "end_by", "hits"])
        for i, r in enumerate(found, 1):
            w.writerow([i, f"{r.start:.3f}", f"{r.end:.3f}", r.end_by, len(r.hits)])
