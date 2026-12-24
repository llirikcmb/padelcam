"""Offline identity: which segments of track are which player.

The roster (padelcam.people.players) labels players online, by position: it is
right while a player stays tracked and usually right when a track is lost
and picked up again nearby. It cannot be right after a jump cut in the
video, or when two players walk off together between points and come back
crossed. Clothing can. This module revisits the roster's labels with the
whole recording in view:

1. Segments: maximal runs of consecutive frames in which the roster gave
   one label to one track, split again where two players part after
   standing within a metre and wherever the appearance changes (ByteTrack
   swaps the ids of two players standing close, without the position jump
   the roster watches for). Each carries the mean appearance
   descriptor of its clean boxes (on court, feet visible, confident).
2. Label models: first the anchor moment, the time when all four labels
   are seen together on four different tracks with the most clean boxes
   (segments alive together are four different people, whatever their
   labels; each label's own longest segment need not be). Models are per
   half of the court: a shirt seen from 15 m through the net is not the
   shirt seen from 5 m. Later rounds rebuild each from the segments
   given that label on that half that also look like it (a model
   rebuilt from everything carrying the label would blend the very
   mistakes being corrected back in); a half a pair had no model for is
   split into two colour clusters, named by the majority label. The
   anchor moment also gives the teams: the two labels on the same half.
3. Labelling (`label_segments`, the costs in `LabelCosts`): every
   segment gets one of the four labels, or none, so that segments
   overlapping in time get different ones, minimising
       sum over segments of  evidence * distance(segment, label model)
                            + prior if the label differs from the roster's
                            (or, for none, a cost growing with length)
     + for each two labels seen at once, a cost per second they break the
       padel rule: partners share a half, opponents face each other
     + a cost if a label reappears further from where it was last seen
       than a player could run (no teleporting across the court)
     + at each serve found by padelcam.people.serves, a cost if the receiving pair
       stands on other sides than at its last receive (each partner keeps
       a side for the set) or if a pair's server changed within a game.
   Evidence grows with the number of clean boxes (capped), so a long,
   clearly visible segment overrides the roster and a glimpse does not.
   "None" lets a short piece cut across a tracker swap stand aside rather
   than block relabelling the long segments on both sides of it. The team
   rule settles what colour cannot at a distance: two dark shirts, one
   near and one far, after the teams change ends; the serve rules settle
   partners, even in identical kits, from the next serve back to the
   moment the two stood together. At most four labelled
   segments are alive at once, so one sweep through time solves it, with
   the labels of the alive segments, what the serves left to remember
   and where each free label was last seen as the state; the BEAM
   cheapest partial labellings are kept at every step.
4. Models are re-estimated from the new labels and the labelling is run
   again, a few rounds. Last, the labels are renamed by the permutation
   that agrees most with the roster, so names stay as the roster gave them.

`resolve` returns the relabelled frames and a report: how many segments,
how much time changed label, and the distances that decided it.
"""

from __future__ import annotations

import bisect
import heapq
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from padelcam.geometry.court import NET_Y
from padelcam.media.cuts import frame_starts as cut_starts
from padelcam.people import appearance
from padelcam.people import serves as serving
from padelcam.people.players import Candidate

LABELS = ("P1", "P2", "P3", "P4")
SPLIT_WINDOW = 15  # clean boxes either side of a candidate appearance change
SPLIT_DISTANCE = 0.35  # mean descriptors either side this far apart: split
INLIER_DISTANCE = 0.3  # segments this close to a model rebuild it
DROP = ""  # the label of a segment left unlabelled
DROP_COST = 1.0  # leaving a segment unlabelled costs this
DROP_PER_S = 0.5  # plus this per second of it
TEAM_PER_S = 0.5  # per second two labels break the team rule while both are seen
RECEIVE_COST = 8.0  # receivers on other sides than at their pair's last receive
SERVE_COST = 3.0  # another server than at the same pair's previous serve ...
GAME_GAP_S = 60.0  # ... if that serve was this recent (same game)
MEET_M = 1.0  # two players this close may leave with each other's track ids
REACH_M = 2.0  # a label may reappear this far from where it was last seen ...
SPEED_MPS = 4.0  # ... plus this much per second away (as the roster's guard)
JUMP_COST = 10.0  # a label jumping further pays this ...
JUMP_PER_M = 1.0  # ... plus this per metre beyond reach
FORGET_S = 5.0  # after this long unseen a label may reappear anywhere
BEAM = 4000  # partial labellings kept per step (label_segments)
MIN_CONF = 0.5  # boxes below this do not shape a segment's appearance
EVIDENCE_PER_BOX = 0.1  # cost units per clean box ...
EVIDENCE_CAP = 5.0  # ... up to this much per segment
ROSTER_PRIOR = 0.5  # cost of overriding the roster's label
ROUNDS = 3


@dataclass
class Segment:
    """A piece of one track that shows one person throughout."""

    id: int
    track: int
    roster_label: str
    t0: float
    t1: float
    frames: list[int] = field(default_factory=list)  # indices into the frame list
    times: list[float] = field(default_factory=list)
    near: list[bool] = field(default_factory=list)  # per frame: feet on the near half
    xy: list[tuple[float, float]] = field(default_factory=list)  # per frame, metres
    clean: list[np.ndarray | None] = field(default_factory=list)  # per frame
    desc: np.ndarray | None = None
    label: str = ""

    @property
    def descs(self) -> list[np.ndarray]:
        """The appearance descriptors of its clean boxes."""
        return [d for d in self.clean if d is not None]

    @property
    def half(self) -> int:
        """1 if mostly on the near half, else 0."""
        return int(sum(self.near) * 2 > len(self.near))

    @property
    def evidence(self) -> float:
        """How much its look counts: grows with its clean boxes, up to EVIDENCE_CAP."""
        return min(EVIDENCE_PER_BOX * len(self.descs), EVIDENCE_CAP)


def _split_point(seg: Segment) -> int | None:
    """Frame position where the appearance changes most, if it changes."""
    idx = [k for k, d in enumerate(seg.clean) if d is not None]
    w = SPLIT_WINDOW
    if len(idx) < 2 * w:
        return None
    D = np.stack(seg.descs)
    cs = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(D, axis=0)])
    best, best_d = None, SPLIT_DISTANCE
    for j in range(w, len(idx) - w + 1):
        a = (cs[j] - cs[j - w]) / w
        b = (cs[j + w] - cs[j]) / w
        d = appearance.distance(a, b)
        if d > best_d:
            best, best_d = j, d
    return None if best is None else idx[best]


def _split(seg: Segment, next_id) -> list[Segment]:
    """The segment cut where its look changes, recursively."""
    k = _split_point(seg)
    if k is None:
        return [seg]
    parts = []
    for lo, hi in ((0, k), (k, len(seg.frames))):
        part = Segment(
            next_id(),
            seg.track,
            seg.roster_label,
            seg.times[lo],
            seg.times[hi - 1],
            seg.frames[lo:hi],
            seg.times[lo:hi],
            seg.near[lo:hi],
            seg.xy[lo:hi],
            seg.clean[lo:hi],
        )
        parts.extend(_split(part, next_id))
    return parts


def _parting(frames: list[tuple[float, dict[str, Candidate]]]) -> set[tuple[int, int]]:
    """(frame, track) where a track parts from another player it was within
    MEET_M of. ByteTrack may hand two players' ids over as they part, with
    no position jump and, far away, no colour change either; a segment
    boundary there lets the labelling swap them where they really met."""
    cuts = set()
    close_prev: set[int] = set()
    for i, (_, assigned) in enumerate(frames):
        cands = list(assigned.values())
        close = set()
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                pa, pb = cands[a].foot.xy_m, cands[b].foot.xy_m
                if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) < MEET_M:
                    close |= {cands[a].track.id, cands[b].track.id}
        for tid in close_prev - close:
            cuts.add((i, tid))
        close_prev = close
    return cuts


def segments(
    frames: list[tuple[float, dict[str, Candidate]]], cuts: Iterable[float] = ()
) -> list[Segment]:
    """Cut the roster's per-frame labels into appearance-pure segments; also
    at every edit cut (a track id the tracker carried over a cut proves
    nothing)."""
    # Strictly consecutive frames: with any gap allowed, a label that skips
    # a frame while another label briefly holds the same person makes two
    # segments of one person "overlap", and the labelling must keep them apart.
    parting = _parting(frames)
    starts = cut_starts([t for t, _ in frames], cuts)
    raw: list[Segment] = []
    open_: dict[str, Segment] = {}
    for i, (t, assigned) in enumerate(frames):
        for lab, c in assigned.items():
            s = open_.get(lab)
            if (
                s is None
                or s.track != c.track.id
                or s.frames[-1] != i - 1
                or (i, c.track.id) in parting
                or i in starts
            ):
                s = Segment(len(raw), c.track.id, lab, t, t)
                raw.append(s)
                open_[lab] = s
            s.t1 = t
            s.frames.append(i)
            s.times.append(t)
            s.near.append(c.foot.xy_m[1] > NET_Y)
            s.xy.append(c.foot.xy_m)
            d = c.track.desc
            good = c.inside and not c.foot.hidden and c.track.conf >= MIN_CONF
            s.clean.append(d if d is not None and good else None)
    counter = iter(range(10**9))
    out: list[Segment] = []
    for s in raw:
        out.extend(_split(s, lambda: next(counter)))
    for k, s in enumerate(out):
        s.id = k
        s.desc = appearance.mean(s.descs) if s.descs else None
        s.label = s.roster_label
    return out


def anchor_moment(segs: list[Segment]) -> dict[str, Segment]:
    """One moment when all four players were seen, as label -> segment.

    Segments alive at the same time on different tracks are different
    people, whatever their labels; each label's own longest segment is not
    (after a silent swap P3's and P4's longest segments can both be the
    same player, and the fourth player then has no model at all). Choose
    the moment whose weakest segment has the most clean boxes.
    """
    seen = [s for s in segs if s.descs]
    best: dict[str, Segment] = {}
    best_score = (0, 0)
    for s in seen:
        alive: dict[str, Segment] = {}
        for o in seen:
            if o.t0 <= s.t0 <= o.t1:
                cur = alive.get(o.roster_label)
                if cur is None or len(o.descs) > len(cur.descs):
                    alive[o.roster_label] = o
        if len({o.track for o in alive.values()}) < len(alive):
            continue
        score = (len(alive), min(len(o.descs) for o in alive.values()))
        if score > best_score:
            best, best_score = alive, score
    return best


def anchor_models(segs: list[Segment]) -> dict:
    """Starting models, keyed (label, half): the segments of the anchor
    moment, each under the label it carries there. Labels missing from that
    moment fall back to their own longest segment."""
    models = {(lab, o.half): o.desc for lab, o in anchor_moment(segs).items()}
    for lab in LABELS:
        own = [s for s in segs if s.roster_label == lab and s.descs]
        if not any(k[0] == lab for k in models) and own:
            best = max(own, key=lambda s: len(s.descs))
            models[(lab, best.half)] = best.desc
    return models


def _model(models: dict, lab: str, half: int) -> np.ndarray | None:
    """The label's model for that half, else for the other half (keys may
    also be bare labels)."""
    for key in ((lab, half), (lab, 1 - half), lab):
        if key in models:
            return models[key]
    return None


def teams(segs: list[Segment]) -> dict[str, int] | None:
    """Which labels play together: the two on the same half at the anchor
    moment. None unless that moment has two players on each half."""
    moment = anchor_moment(segs)
    if len(moment) != len(LABELS):
        return None
    near = {lab for lab, o in moment.items() if sum(o.near) * 2 > len(o.near)}
    if len(near) != 2:
        return None
    return {lab: int(lab in near) for lab in LABELS}


def _desc(s: Segment) -> np.ndarray:
    """The segment's descriptor, where the caller kept only segments with one."""
    if s.desc is None:
        raise ValueError(f"segment {s.id} has no appearance descriptor")
    return s.desc


def _two_means(segs: list[Segment]) -> tuple[list[int], list[np.ndarray]]:
    """Split segments into two appearance clusters (weighted by clean boxes)."""
    X = np.stack([_desc(s) for s in segs])
    w = np.array([len(s.descs) for s in segs], float)
    D = np.array([[appearance.distance(a, b) for b in X] for a in X])
    i = int(np.argmax(w))
    j = int(np.argmax(D[i] * np.sqrt(w)))
    centres = [X[i], X[j]]
    assign = [0] * len(segs)
    for _ in range(10):
        assign = [
            int(appearance.distance(x, centres[1]) < appearance.distance(x, centres[0]))
            for x in X
        ]
        for c in (0, 1):
            members = [k for k, a in enumerate(assign) if a == c]
            if members:
                centres[c] = np.average(X[members], axis=0, weights=w[members])
    return assign, centres


def label_models(
    segs: list[Segment], prev: dict, team: dict[str, int] | None = None
) -> dict:
    """Models keyed (label, half). A model the previous round had is
    rebuilt from the segments given that label on that half that look
    like it. A pair seen on a half it had no model for (after the change of
    ends) is split there into two colour clusters, each named by the label
    most of its clean boxes were labelled as: a player looks different from
    15 m than from 5 m (in B the navy shirt far away is nearer the black one
    close up than the navy one close up), so a model from the other half
    misleads."""
    models = {}
    for half in (0, 1):
        for lab in LABELS:
            ref = prev.get((lab, half))
            if ref is None:
                continue
            descs = [
                d
                for s in segs
                if s.label == lab
                and s.half == half
                and s.desc is not None
                and appearance.distance(s.desc, ref) < INLIER_DISTANCE
                for d in s.descs
            ]
            models[(lab, half)] = appearance.mean(descs) if descs else ref
        pairs = (
            [[lab for lab in LABELS if team[lab] == k] for k in (0, 1)]
            if team is not None
            else [[lab] for lab in LABELS]
        )
        for pair in pairs:
            if all((lab, half) in models for lab in pair):
                continue
            own = [
                s
                for s in segs
                if s.label in pair and s.half == half and s.desc is not None
            ]
            if len(pair) == 1 or len(own) < 2:
                for lab in pair:
                    descs = [d for s in own if s.label == lab for d in s.descs]
                    if (lab, half) not in models and descs:
                        models[(lab, half)] = appearance.mean(descs)
                continue
            assign, centres = _two_means(own)
            votes = np.zeros((2, len(pair)))
            for s, a in zip(own, assign, strict=True):
                votes[a, pair.index(s.label)] += len(s.descs)
            rows, cols = linear_sum_assignment(-votes)
            for r, c in zip(rows, cols, strict=True):
                if (pair[c], half) not in models:
                    models[(pair[c], half)] = centres[r]
    return models


def _violations(a: Segment, b: Segment) -> tuple[int, int]:
    """Frames both segments share in which they are on different halves,
    and on the same half."""
    lo = max(a.frames[0], b.frames[0])
    hi = min(a.frames[-1], b.frames[-1])
    if hi < lo:
        return 0, 0
    na = np.array(a.near[lo - a.frames[0] : hi - a.frames[0] + 1])
    nb = np.array(b.near[lo - b.frames[0] : hi - b.frames[0] + 1])
    apart = int(np.count_nonzero(na != nb))
    return apart, len(na) - apart


class Step(IntEnum):
    """What happens at one moment of `label_segments`' sweep through time.
    At the same moment segments end first, then start, then a serve is
    judged."""

    SEGMENT_ENDS = 0
    SEGMENT_STARTS = 1
    SERVE = 2


class ServeMemory(NamedTuple):
    """What a labelling remembers of the serves so far, for the serve rules."""

    serving_team: int | None  # the team of the last server (0 or 1)
    server: str | None  # the label of the last server
    left_receiver: tuple[str | None, str | None]  # per team, at its last receive


class State(NamedTuple):
    """One partial labelling in `label_segments`, up to the current moment."""

    on: frozenset[tuple[int, str]]  # (segment id, label) of segments running now
    serves: ServeMemory
    last_on: tuple[int | None, ...]  # per label of LABELS: the segment it was
    # last on while it is free (for the motion rule), else None


class LabelCosts:
    """What a labelling of the segments costs: how unlike their labels'
    clothes the segments look, plus penalties for breaking the rules of
    the game and of motion. Lower is better; the numbers are only compared
    with each other.

    - Look (`look`): how unlike its label's colour model a segment is,
      times its evidence, plus ROSTER_PRIOR against the roster's label.
      Leaving it unlabelled (DROP) costs DROP_COST + DROP_PER_S a second
      instead: the few seconds around a tracker swap often hold a piece
      that overlaps both neighbours, and with four labels only it would
      block relabelling the long segments on either side.
    - Teams (`teams`, with `team`): two labels seen at the same time pay
      TEAM_PER_S for every second they break the padel rule, partners
      share a half and opponents do not. Colour alone cannot tell a dark
      shirt far away from another dark shirt close up; the rule settles it.
    - Motion (`jump`): a label that starts a segment further from where it
      was last seen than a player could run (REACH_M + SPEED_MPS * gap)
      pays JUMP_COST plus JUMP_PER_M per metre beyond. Without it a swap
      the serve rules ask for lands on any segment boundary and both
      labels jump across the court; with it the swap goes where the two
      players actually met. Not across an edit cut (`cuts`, sorted times):
      there a player may be anywhere.
    - Serves (`serve`): the receiving pair keeps its sides (RECEIVE_COST
      if the pair's left receiver is not the one of its last receive), and
      a pair's server does not change within a game (SERVE_COST if the
      same pair served last, less than GAME_GAP_S ago, by the other
      partner).
    """

    def __init__(
        self,
        segs: list[Segment],
        models: dict,
        team: dict[str, int] | None = None,
        fps: float = 25.0,
        cuts: Sequence[float] = (),
    ) -> None:
        self.by_id = {s.id: s for s in segs}
        self.models = models
        self.team = team
        self.fps = fps
        self.cuts = cuts
        self._pairs: dict[tuple[int, int], tuple[int, int]] = {}  # _violations
        # the beam asks the same few hundred thousand questions millions of
        # times: answers kept (the models do not change during a labelling)
        self._looks: dict[tuple[int, str], float] = {}
        self._jumps: dict[tuple[int | None, int], float] = {}

    def look(self, s: Segment, lab: str) -> float:
        """Segment `s` labelled `lab` (or DROP)."""
        key = (s.id, lab)
        if key not in self._looks:
            self._looks[key] = self._look(s, lab)
        return self._looks[key]

    def _look(self, s: Segment, lab: str) -> float:
        if lab == DROP:
            return DROP_COST + DROP_PER_S * (s.t1 - s.t0)
        c = ROSTER_PRIOR if lab != s.roster_label else 0.0
        if s.desc is not None and (m := _model(self.models, lab, s.half)) is not None:
            c += s.evidence * appearance.distance(s.desc, m)
        return c

    def teams(self, s: Segment, lab: str, on: frozenset) -> float:
        """Segment `s` labelled `lab` against the segments running now
        (`on`: segment id, label)."""
        if self.team is None or lab == DROP:
            return 0.0
        seconds = 0
        for oid, olab in on:
            if olab == DROP:
                continue
            key = (oid, s.id)
            if key not in self._pairs:
                self._pairs[key] = _violations(self.by_id[oid], s)
            apart, together = self._pairs[key]
            seconds += apart if self.team[olab] == self.team[lab] else together
        return TEAM_PER_S * seconds / self.fps

    def jump(self, prev: int | None, s: Segment) -> float:
        """A label last on segment `prev` (None: forgotten) starting segment `s`."""
        key = (prev, s.id)
        if key not in self._jumps:
            self._jumps[key] = self._jump(prev, s)
        return self._jumps[key]

    def _jump(self, prev: int | None, s: Segment) -> float:
        if prev is None or not s.xy:
            return 0.0
        p = self.by_id[prev]
        dt = s.t0 - p.t1
        if dt > FORGET_S or not p.xy:
            return 0.0
        if bisect.bisect_right(self.cuts, s.t0 + 1e-6) > bisect.bisect_right(
            self.cuts, p.t1 + 1e-6
        ):
            return 0.0  # an edit cut in between
        d = float(np.hypot(s.xy[0][0] - p.xy[-1][0], s.xy[0][1] - p.xy[-1][1]))
        excess = d - (REACH_M + SPEED_MPS * max(dt, 0.0))
        return JUMP_COST + JUMP_PER_M * excess if excess > 0 else 0.0

    def serve(
        self, roles: dict[str, int], on: frozenset, memory: ServeMemory, recent: bool
    ) -> tuple[float, ServeMemory]:
        """One serve (role -> segment id) given who is who now (`on`), and
        what to remember of it; `recent`: the last serve was within
        GAME_GAP_S."""
        team = self.team
        if team is None:  # no pairs known (label_segments then asks no serves)
            return 0.0, memory
        label_of = dict(on)
        who = {role: label_of.get(sid, DROP) for role, sid in roles.items()}
        serving_team, last_server, left_receiver = memory
        cost = 0.0
        server = who.get("server", DROP)
        if server != DROP:
            # within a game a pair serves by the same partner
            same_pair = serving_team == team[server]
            if same_pair and recent and last_server not in (None, server):
                cost += SERVE_COST
            serving_team, last_server = team[server], server
        left, right = who.get("rcv_left", DROP), who.get("rcv_right", DROP)
        if DROP not in (left, right) and team[left] == team[right]:
            # the receiving pair keeps its sides
            pair = team[left]
            if left_receiver[pair] is not None and left_receiver[pair] != left:
                cost += RECEIVE_COST
            left_receiver = (
                (left, left_receiver[1]) if pair == 0 else (left_receiver[0], left)
            )
        return cost, ServeMemory(serving_team, last_server, left_receiver)


def label_segments(
    segs: list[Segment],
    costs: LabelCosts,
    serves: Sequence[tuple[float, dict[str, int]]] = (),
) -> None:
    """Give every segment a player label (P1-P4) or none (DROP): the
    labelling of lowest total cost (LabelCosts) in which no two segments
    running at the same time share a label. Sets `label` on every segment.
    Serves (time, role -> segment id; roles server, mate, rcv_left,
    rcv_right) count only when the costs know the teams.

    One sweep through time (see Step) keeps the BEAM cheapest partial
    labellings (State)."""
    if not segs:
        return
    # (time, what happens, segment id or for a serve its index in `serves`)
    steps = []
    for s in segs:
        steps.append((s.t0, Step.SEGMENT_STARTS, s.id))
        steps.append((s.t1 + 1e-6, Step.SEGMENT_ENDS, s.id))
    if costs.team is not None:
        for k, (t, _) in enumerate(serves):
            steps.append((t, Step.SERVE, k))
    steps.sort()
    by_id = costs.by_id
    slot = {lab: k for k, lab in enumerate(LABELS)}

    def put(last_on: tuple, lab: str, sid: int | None) -> tuple:
        """`last_on` with label `lab` now last on segment `sid`."""
        k = slot[lab]
        return last_on[:k] + (sid,) + last_on[k + 1 :]

    def forget(last_on: tuple, t: float) -> tuple:
        """`last_on` without the segments that ended over FORGET_S before t."""
        return tuple(
            None if sid is None or t - by_id[sid].t1 > FORGET_S else sid
            for sid in last_on
        )

    def offer(new: dict, state: State, cost: float, back) -> None:
        """Keep `state` in `new` unless an equal one is already as cheap."""
        if state not in new or cost < new[state][0]:
            new[state] = (cost, back)

    # every state's cost so far and how it got there: a linked list of
    # its (segment id, label) choices, newest first
    empty = State(
        frozenset(), ServeMemory(None, None, (None, None)), (None,) * len(LABELS)
    )
    states: dict[State, tuple[float, tuple | None]] = {empty: (0.0, None)}
    last_serve_t = -1e9
    for t, step, ref in steps:
        new: dict[State, tuple[float, tuple | None]] = {}
        if step == Step.SEGMENT_STARTS:
            sid, s = ref, by_id[ref]
            forgot: dict[tuple, tuple] = {}  # many states share a last_on
            for state, (cost, back) in states.items():
                taken = {lab for _, lab in state.on}
                if state.last_on not in forgot:
                    forgot[state.last_on] = forget(state.last_on, t)
                last_on = forgot[state.last_on]
                for lab in (*LABELS, DROP):
                    if lab != DROP and lab in taken:
                        continue
                    c = cost + costs.look(s, lab) + costs.teams(s, lab, state.on)
                    if lab != DROP:
                        c += costs.jump(last_on[slot[lab]], s)
                    nxt = State(
                        state.on | {(sid, lab)},
                        state.serves,
                        last_on if lab == DROP else put(last_on, lab, None),
                    )
                    offer(new, nxt, c, ((sid, lab), back))
        elif step == Step.SEGMENT_ENDS:
            sid = ref
            for state, (cost, back) in states.items():
                lab = dict(state.on)[sid]
                nxt = State(
                    frozenset(p for p in state.on if p[0] != sid),
                    state.serves,
                    state.last_on if lab == DROP else put(state.last_on, lab, sid),
                )
                offer(new, nxt, cost, back)
        else:  # Step.SERVE
            roles = serves[ref][1]
            recent = t - last_serve_t <= GAME_GAP_S
            last_serve_t = t
            for state, (cost, back) in states.items():
                c, memory = costs.serve(roles, state.on, state.serves, recent)
                offer(new, state._replace(serves=memory), cost + c, back)
        if len(new) > BEAM:
            new = dict(heapq.nsmallest(BEAM, new.items(), key=lambda kv: kv[1][0]))
        states = new
    _, back = min(states.values(), key=lambda v: v[0])
    while back is not None:
        (sid, lab), back = back
        by_id[sid].label = lab


def _keep_roster_names(
    segs: list[Segment], models: dict[tuple[str, int], np.ndarray]
) -> dict[tuple[str, int], np.ndarray]:
    """Rename the new labels to agree with the roster's for as many
    seconds as possible. The names are arbitrary (the anchor moment may
    catch the pair after a swap); keeping the roster's makes the output
    comparable to it and the report count only real corrections."""
    labs = [lab for lab in LABELS]
    overlap = np.zeros((len(labs), len(labs)))
    for s in segs:
        if s.label != DROP:
            overlap[labs.index(s.label), labs.index(s.roster_label)] += s.t1 - s.t0
    rows, cols = linear_sum_assignment(-overlap)
    rename = {labs[r]: labs[c] for r, c in zip(rows, cols, strict=True)}
    for s in segs:
        if s.label != DROP:
            s.label = rename[s.label]
    return {(rename[k[0]], k[1]): m for k, m in models.items()}


@dataclass
class Report:
    """What `resolve` changed, for the command line's report."""

    segments: int
    relabelled: int
    relabelled_s: float
    dropped_s: float
    total_s: float
    changes: list[tuple[float, float, int, str, str, float, float]]
    # (t0, t1, track, roster label, new label, distance to roster model,
    #  distance to new model)


def serve_roles(
    frames: list[tuple[float, dict[str, Candidate]]], segs: list[Segment]
) -> list[tuple[float, dict[str, int]]]:
    """Detected serves as (time, role -> segment id)."""
    seg_at = {}
    for s in segs:
        for i in s.frames:
            seg_at[(i, frames[i][1][s.roster_label].track.id)] = s.id
    out = []
    for sv in serving.detect(frames):
        roles = {}
        for role in ("server", "mate", "rcv_left", "rcv_right"):
            tid = getattr(sv, role)
            at = sv.rcv_frame if role.startswith("rcv") else sv.frame
            if tid is not None and at is not None and (at, tid) in seg_at:
                roles[role] = seg_at[(at, tid)]
        out.append((sv.t, roles))
    return out


def resolve(
    frames: list[tuple[float, dict[str, Candidate]]],
    rounds: int = ROUNDS,
    use_serves: bool = True,
    cuts: Iterable[float] = (),
) -> tuple[list[dict[str, Candidate]], list[Segment], Report]:
    """Relabel the roster's frames; see the module docstring. `cuts` are
    edit cut times (padelcam.media.cuts)."""
    cuts = sorted(cuts)
    segs = segments(frames, cuts)
    models = anchor_models(segs)
    team = teams(segs)
    times = [t for t, _ in frames]
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 25.0
    srv = serve_roles(frames, segs) if use_serves else []
    for _ in range(rounds):
        label_segments(segs, LabelCosts(segs, models, team, fps, cuts), srv)
        models = label_models(segs, models, team)
    models = _keep_roster_names(segs, models)
    out: list[dict[str, Candidate]] = [{} for _ in frames]
    for s in segs:
        if s.label == DROP:
            continue
        for i in s.frames:
            out[i][s.label] = frames[i][1][s.roster_label]
    return out, segs, _report(segs, models)


def _report(segs: list[Segment], models: dict) -> Report:
    """What the labelling changed against the roster: every relabelled
    segment with its distance to the old and the new label's model."""
    changes = []
    for s in segs:
        if s.label == s.roster_label:
            continue
        m_old = _model(models, s.roster_label, s.half)
        m_new = _model(models, s.label, s.half) if s.label != DROP else None
        d_old = (
            appearance.distance(s.desc, m_old)
            if s.desc is not None and m_old is not None
            else float("nan")
        )
        d_new = (
            appearance.distance(s.desc, m_new)
            if s.desc is not None and m_new is not None
            else float("nan")
        )
        changes.append((s.t0, s.t1, s.track, s.roster_label, s.label, d_old, d_new))
    return Report(
        segments=len(segs),
        relabelled=len(changes),
        relabelled_s=sum(c[1] - c[0] for c in changes if c[4] != DROP),
        dropped_s=sum(c[1] - c[0] for c in changes if c[4] == DROP),
        total_s=sum(s.t1 - s.t0 for s in segs),
        changes=changes,
    )
