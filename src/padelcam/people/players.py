"""From tracked people to the four players and their floor positions.

Pure geometry and bookkeeping, no ML, and fast enough to rerun on stored
tracks while tuning. In order:

1. Feet. A person stands at the bottom centre of their box, unless the
   box is cut from below: by the bottom edge of the frame (a player right
   under a back-wall camera) or by another person's box (a far player
   behind a near one). A cut box is shorter than the person, so the feet
   are extrapolated from the box top with the person's own height: the
   median height of that track's recent clean boxes (`TrackHeights`). With
   a low camera the head row hardly moves with depth, so a global "height
   by row" rule (`HeightModel`) cannot tell a cut box from a smaller person
   further away; it is only the fallback for a track with no clean history
   yet. The net is not an occluder: the mesh is see-through.

2. Court filter (`on_court`). A track is a player candidate when its foot
   point, through the lens model and the homography, lies on the court plus
   a small margin, wider next to the net posts where the openings are.
   Spectators, the bench, people in the corridor behind the glass and the
   neighbouring court fail this test; their boxes may overlap the court in
   the picture, their feet do not map into it. A player who steps out
   through the doors at the net is still followed up to `outside_m` beyond
   the side walls, flagged as off court, so that they keep their label;
   only an inside candidate can be given a label, and not on a net post
   (posts and bags against them are detected as people).

3. Roster. Four slots P1..P4. A slot follows its track id while the track
   lives and stays within reach (what a player can cover in the time since
   the last frame); a jump beyond reach means the tracker swapped ids, and
   the slot lets go. A lost slot is held for `hold_s` and handed to the
   nearest candidate that appears within reach of the last position; a
   candidate beyond reach of every held slot waits for an empty or expired
   slot, because a player cannot be 12 m from where they stood a moment
   ago, but a ghost can. New assignments need `min_conf`. Every handover is
   logged with the distance, so the report can say how often identity had
   to be recovered and how sure each recovery was. At an edit cut
   (`padelcam.media.cuts`) reach means nothing: every slot lets go and takes the
   nearest new candidate.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from padelcam.config import PlayersConfig
from padelcam.files import Position
from padelcam.geometry import court
from padelcam.geometry.court import Homography
from padelcam.geometry.lens import Lens
from padelcam.media.cuts import frame_starts
from padelcam.people.detect.base import Track

SHORT_BOX = 0.9  # a cut box must be under this fraction of the known height
MAX_EXTEND = 0.7  # never add more than this fraction of the known height
OVERLAP = 0.5  # share of a box's bottom edge inside another box that cuts it

# why the bottom of a box may not be the feet (Foot.hidden; kept in the
# positions file)
NOT_CUT = ""  # it is the feet
CUT_BY_FRAME = "frame"  # the box reaches the bottom edge of the picture
CUT_BY_PERSON = "box"  # another person's box is in front of its bottom


@dataclass
class HeightModel:
    """Box height in px of an upright person whose feet are on row `y`:
    `a + b * y`. Negative `a / b` is the horizon row."""

    a: float
    b: float
    samples: int = 0

    def predict(self, foot_y: np.ndarray | float) -> np.ndarray | float:
        """Box height in px of an upright person with their feet on row foot_y."""
        return self.a + self.b * foot_y

    def foot_from_top(self, top_y: float) -> float:
        """Row of the feet of a person whose head top is on `top_y`."""
        return (top_y + self.a) / (1 - self.b)

    @classmethod
    def fit(
        cls, foot_y: np.ndarray, height: np.ndarray, min_samples: int = 30
    ) -> HeightModel | None:
        """Robust straight line through (foot row, box height). Starts from
        a Theil-Sen slope and then keeps only the boxes that are about as
        tall as the line says, so short boxes (hidden legs, bent players)
        do not drag it down. None when there is too little data."""
        fy = np.asarray(foot_y, float)
        h = np.asarray(height, float)
        keep = np.isfinite(fy) & np.isfinite(h) & (h > 0)
        fy, h = fy[keep], h[keep]
        if len(fy) < min_samples:
            return None
        rng = np.random.default_rng(0)
        n = min(len(fy), 400)
        idx = rng.choice(len(fy), n, replace=False)
        i, j = np.triu_indices(n, 1)
        dy = fy[idx][j] - fy[idx][i]
        ok = np.abs(dy) > 20
        slopes = (h[idx][j] - h[idx][i])[ok] / dy[ok]
        if len(slopes) == 0:
            return None
        b = float(np.median(slopes))
        a = float(np.median(h - b * fy))
        for _ in range(3):
            pred = a + b * fy
            good = (h >= 0.85 * pred) & (h <= 1.25 * pred)
            if good.sum() < min_samples:
                break
            b, a = np.polyfit(fy[good], h[good], 1)
        return cls(float(a), float(b), len(fy))


@dataclass
class Geometry:
    """Everything the foot estimate needs about the picture."""

    hom: Homography
    lens: Lens
    frame_hw: tuple[int, int]
    heights: HeightModel | None = None

    def to_metres(self, foot_px: np.ndarray) -> np.ndarray:
        return self.hom.to_metres(self.lens.undistort(foot_px))


def cut_from_below(track: Track, others: list[Track], geo: Geometry) -> str:
    """Why the bottom of this box may not be the feet: CUT_BY_FRAME,
    CUT_BY_PERSON, or NOT_CUT when it looks clean. The net is not an
    occluder: its mesh is see-through, and the top tape hides a few pixels
    at most."""
    x1, _, x2, y2 = track.xyxy
    if y2 >= geo.frame_hw[0] - 2:
        return CUT_BY_FRAME
    for o in others:
        if o.id == track.id or o.xyxy[3] <= y2:
            continue  # not in front
        ox1, oy1, ox2, _ = o.xyxy
        if oy1 < y2 and (min(x2, ox2) - max(x1, ox1)) > OVERLAP * (x2 - x1):
            return CUT_BY_PERSON
    return NOT_CUT


class TrackHeights:
    """Median height of each track's recent clean boxes."""

    def __init__(self, memory_s: float) -> None:
        self.memory_s = memory_s
        self._hist: dict[int, deque[tuple[float, int]]] = {}

    def add(self, tid: int, t_s: float, height: int) -> None:
        q = self._hist.setdefault(tid, deque())
        q.append((t_s, height))
        while q and t_s - q[0][0] > self.memory_s:
            q.popleft()

    def get(self, tid: int, t_s: float, min_samples: int = 5) -> float | None:
        q = self._hist.get(tid)
        if not q:
            return None
        hs = [h for t, h in q if t_s - t <= self.memory_s]
        return float(np.median(hs)) if len(hs) >= min_samples else None


@dataclass
class Foot:
    """Where a person stands: in pixels, in court metres, and whether it was
    extrapolated."""

    xy_px: tuple[float, float]
    xy_m: tuple[float, float]
    hidden: str  # why the feet were extrapolated: CUT_BY_..., or NOT_CUT


def foot_point(
    track: Track, geo: Geometry, cut: str = NOT_CUT, known_height: float | None = None
) -> Foot:
    """Where the person in `track` stands. If the bottom of the box is cut (`cut`), the
    feet are extrapolated from the head with the person's known height or the height
    model."""
    x1, y1, x2, y2 = track.xyxy
    cx, bottom = (x1 + x2) / 2, float(y2)
    hidden = NOT_CUT
    if cut:
        guess: float | None
        full: float | None
        if known_height is not None:
            guess = y1 + known_height
            full = known_height
        elif geo.heights is not None and geo.heights.b < 1:
            guess = geo.heights.foot_from_top(y1)
            full = float(geo.heights.predict(guess))
        else:
            guess = full = None
        if (
            guess is not None
            and full is not None
            and (y2 - y1) < SHORT_BOX * full
            and bottom < guess <= bottom + MAX_EXTEND * full
        ):
            bottom, hidden = guess, cut
    xm, ym = geo.to_metres(np.array([[cx, bottom]]))[0]
    return Foot((cx, bottom), (float(xm), float(ym)), hidden)


@dataclass
class Candidate:
    """A person who may be a player in this frame: their track and where they stand."""

    track: Track
    foot: Foot
    inside: bool = True  # on the court (plus margin), not just near it

    @property
    def xy_m(self) -> tuple[float, float]:
        return self.foot.xy_m


NET_POSTS = ((0.0, court.NET_Y), (court.WIDTH_M, court.NET_Y))


def inside_court(xy_m: tuple[float, float], cfg: PlayersConfig) -> bool:
    """Where a person may be given a player label: the court plus a margin
    for box noise, wider at the openings next to the net posts, narrow
    behind the back walls, and not on a net post."""
    x, y = xy_m
    side = cfg.opening_m if abs(y - court.NET_Y) <= cfg.opening_m else cfg.margin_m
    end = cfg.back_margin_m
    if not (-side <= x <= court.WIDTH_M + side and -end <= y <= court.LENGTH_M + end):
        return False
    return all(np.hypot(x - px, y - py) > cfg.post_radius_m for px, py in NET_POSTS)


def near_court(xy_m: tuple[float, float], cfg: PlayersConfig) -> bool:
    """Where a labelled player is still followed: `outside_m` beyond the
    side walls, `follow_behind_m` behind the back walls."""
    x, y = xy_m
    m = cfg.margin_m + cfg.outside_m
    b = cfg.follow_behind_m
    return -m <= x <= court.WIDTH_M + m and -b <= y <= court.LENGTH_M + b


def on_court(
    tracks: list[Track],
    geo: Geometry,
    cfg: PlayersConfig,
    t_s: float = 0.0,
    heights: TrackHeights | None = None,
) -> list[Candidate]:
    """Candidates among `tracks` (inside the court or within `outside_m` of
    it), feet estimated; `heights`, when given, is updated with this
    frame's clean boxes."""
    out = []
    for t in tracks:
        cut = cut_from_below(t, tracks, geo)
        known = heights.get(t.id, t_s) if heights else None
        f = foot_point(t, geo, cut, known)
        if heights is not None and not cut:
            heights.add(t.id, t_s, t.height)
        if inside_court(f.xy_m, cfg):
            out.append(Candidate(t, f, True))
        elif near_court(f.xy_m, cfg):
            out.append(Candidate(t, f, False))
    return out


def height_samples(
    frames: list[list[Track]], geo: Geometry, cfg: PlayersConfig
) -> tuple[np.ndarray, np.ndarray]:
    """(foot row, box height) of every clean box that stands on the court,
    for `HeightModel.fit`."""
    fy, h = [], []
    plain = Geometry(geo.hom, geo.lens, geo.frame_hw)  # no height model yet
    for tracks in frames:
        for t in tracks:
            if cut_from_below(t, tracks, plain):
                continue
            if inside_court(foot_point(t, plain).xy_m, cfg):
                fy.append(t.xyxy[3])
                h.append(t.height)
    return np.array(fy, float), np.array(h, float)


@dataclass
class Slot:
    """One player label (P1-P4) and the track that carries it now."""

    label: str
    track_id: int | None = None
    last_track: int | None = None  # the id before a swap let go of it
    xy_m: tuple[float, float] | None = None
    last_seen: float = -1.0
    handovers: int = 0
    after_cut: bool = False  # an edit cut since last seen: position is void


@dataclass
class Handover:
    """A label passing from one track to another."""

    t_s: float
    label: str
    from_track: int | None
    to_track: int
    distance_m: float  # from the last known position
    gap_s: float


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance between two points."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class Roster:
    """The four player labels, kept frame to frame on the tracks (see `update`)."""

    cfg: PlayersConfig
    slots: list[Slot] = field(
        default_factory=lambda: [Slot(f"P{i}") for i in range(1, 5)]
    )
    log: list[Handover] = field(default_factory=list)
    swaps: int = 0  # alive tracks dropped for jumping beyond reach

    def _reach(self, s: Slot, t_s: float) -> float:
        """How far from its last position slot `s` may be picked up at t_s."""
        return self.cfg.handover_m + self.cfg.speed_mps * (t_s - s.last_seen)

    def _take(self, s: Slot, c: Candidate, t_s: float) -> None:
        """Slot `s` takes candidate `c`; a change of track is logged as a handover."""
        tid = c.track.id
        prev = s.track_id if s.track_id is not None else s.last_track
        if prev is not None and prev != tid:
            d = _dist(c.xy_m, s.xy_m) if s.xy_m is not None else float("nan")
            self.log.append(Handover(t_s, s.label, prev, tid, d, t_s - s.last_seen))
            s.handovers += 1
        s.track_id, s.last_track, s.xy_m, s.last_seen = tid, None, c.xy_m, t_s
        s.after_cut = False

    def cut(self) -> None:
        """An edit cut: every player may now be anywhere. Slots let go of
        their tracks (an id that survives a cut proves nothing) and stop
        holding; each then takes the nearest new candidate, a guess the
        identity labelling corrects."""
        for s in self.slots:
            if s.track_id is not None:
                s.last_track = s.track_id
            s.track_id = None
            s.after_cut = True

    def update(self, cands: list[Candidate], t_s: float) -> dict[str, Candidate]:
        """Give this frame's candidates the player labels: label -> candidate.
        Candidates no label takes are dropped."""
        free = {cand.track.id: cand for cand in cands}
        chosen: dict[str, Candidate] = {}
        # 1. slots whose track is still alive and has not jumped
        for slot in self.slots:
            if slot.track_id is None or (cand := free.get(slot.track_id)) is None:
                continue
            if slot.xy_m is not None and _dist(cand.xy_m, slot.xy_m) > self._reach(
                slot, t_s
            ):
                self.swaps += 1
                # the tracker gave this id to someone else
                slot.track_id, slot.last_track = None, slot.track_id
                continue
            free.pop(slot.track_id)
            slot.xy_m, slot.last_seen = cand.xy_m, t_s
            chosen[slot.label] = cand
        eligible = {
            tid: cand
            for tid, cand in free.items()
            if cand.inside and cand.track.conf >= self.cfg.min_conf
        }
        # 2. slots still held take the nearest eligible track within reach
        held = [
            (slot, slot.xy_m)
            for slot in self.slots
            if slot.label not in chosen
            and slot.xy_m is not None
            and not slot.after_cut
            and t_s - slot.last_seen <= self.cfg.hold_s
        ]
        for slot, xy in sorted(held, key=lambda h: h[0].last_seen, reverse=True):
            best, best_d = None, self._reach(slot, t_s)
            for tid, cand in eligible.items():
                d = _dist(cand.xy_m, xy)
                if d < best_d:
                    best, best_d = tid, d
            if best is not None:
                cand = eligible.pop(best)
                self._take(slot, cand, t_s)
                chosen[slot.label] = cand
        # 3. empty or expired slots take what is left, nearest first
        for slot in self.slots:
            if slot.label in chosen or not eligible:
                continue
            if slot.track_id is not None and t_s - slot.last_seen <= self.cfg.hold_s:
                continue  # still held, nothing within reach appeared
            last_xy = slot.xy_m
            if last_xy is None:
                tid = next(iter(eligible))
            else:
                tid = min(eligible, key=lambda k: _dist(eligible[k].xy_m, last_xy))
            cand = eligible.pop(tid)
            self._take(slot, cand, t_s)
            chosen[slot.label] = cand
        return chosen


def assign(
    frames: list[tuple[float, list[Track]]],
    geo: Geometry,
    cfg: PlayersConfig,
    cuts: Iterable[float] = (),
) -> tuple[list[dict[str, Candidate]], Roster, Geometry]:
    """Two passes over stored tracks: fit the height model, then estimate
    feet and assign players frame by frame. Returns per-frame assignments,
    the roster with its handover log, and the geometry with the model.
    `cuts` are edit cut times (padelcam.media.cuts)."""
    fy, h = height_samples([t for _, t in frames], geo, cfg)
    geo = Geometry(geo.hom, geo.lens, geo.frame_hw, HeightModel.fit(fy, h))
    roster = Roster(cfg)
    heights = TrackHeights(cfg.height_memory_s)
    starts = frame_starts([t for t, _ in frames], cuts)
    out = []
    for i, (t, tracks) in enumerate(frames):
        if i in starts:
            roster.cut()
        out.append(roster.update(on_court(tracks, geo, cfg, t, heights), t))
    return out, roster, geo


def positions(rows, assigned) -> Iterator[tuple[int, float, dict[str, Position]]]:
    """What `padelcam players --positions` writes (padelcam.files): per
    frame, each player's track, feet in metres, box, how the feet were
    found and whether on the court. `rows` are (frame, t, tracks) as read
    from the tracks file."""
    for (index, t_s, _), a in zip(rows, assigned, strict=True):
        yield (
            index,
            t_s,
            {
                k: Position(c.track.id, c.xy_m, c.track.xyxy, c.foot.hidden, c.inside)
                for k, c in a.items()
            },
        )
