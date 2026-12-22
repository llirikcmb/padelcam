"""Balls of other courts, told apart by what the later stages know: when
the ball is in play (the in-play model, from the players' poses), where
our players stand and where their hands are. These rules clean the final
ball track (the report, `padelcam ball-eval`); the hit candidates are
found before the poses and do without them.

The next court's ball, seen through the far glass or past a side wall,
is small and faint and mostly flies while ours is out of play. In the
picture our court is the floor between its side walls, and above it only
up to the foot of the far wall; "outside" is the rest. A ball high above
our court is outside in the picture too, and so is one at a far player's
feet against the back glass, so no rule throws a tracklet out for being
outside alone. Each rule is on a tracklet (padelcam.ball.track):

1. Weak and outside. At least half outside our court, small (an extent under
   WEAK_EXTENT_PX) and faint (a mean peak under WEAK_PEAK). Kept if it
   starts or ends at a hand of one of our players (within WRIST_REACH of
   their box height): a far player bouncing the ball before the serve,
   the ball at a far racket.
2. At the feet. At least FEET_SHARE of its points in the bottom band of
   one person's box (from FEET_BAND of its height down to just below
   it), barely moving up or down in the box (under FEET_SPREAD): a shoe,
   anyone's. A runner's supporting foot stays put while the box moves on
   and the other foot moves with it; neither moves up or down in the box.
3. In a pause. At least half between rallies (the in-play stretches widened by
   PAUSE_MARGIN_S; stretches shorter than MIN_RALLY_S are a server
   bouncing the ball and are left out), at least half outside, and
   neither end within PAUSE_REACH box heights of one of our players:
   someone else's ball. Kept if it comes out of the blind zone: it starts
   at an edge of the picture (within EDGE of its size) and reaches our
   near half. A lob that left the picture at the top, a ball back from a
   corner out of sight: its link to a player is out of the picture.
4. See-through. padelcam.ball.flight.ghost also where our ball would be
   only SEE_THROUGH_PX wide (from the net to mid-court): a reflection of
   the court behind the camera, crossing our near half. The hit
   candidates keep flight.ghost's own size.
5. A bounce beyond the far wall. The tracklet falls in the picture for
   BOUNCE_POINTS points, turns at its lowest point there and rises for
   BOUNCE_POINTS more, at least BOUNCE_SPEED either way and with no step
   faster than BOUNCE_STEP; the turn lies BOUNCE_ABOVE_PX or more above
   the foot of our far wall, not within PAUSE_REACH box heights of one of
   our players. A ball bouncing on a court behind ours (or met there by
   someone's racket): the whole tracklet goes, before the bounce and
   after. The tracker often cuts the path at the turn: one tracklet
   ends falling and the next starts rising, within BOUNCE_GAP_S. The two
   are tested as one path, turning where they meet, and both go. Our far
   players are kept by their boxes: their overheads turn up there too.

Thresholds were set on A, C and C2 50:00 (docs/measurements.md).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam import config, cuts, rallies
from padelcam.ball import flight
from padelcam.ball.carried import Box, load_boxes
from padelcam.ball.reject import rejector as court_rejector
from padelcam.ball.track import Tracklet, tracklets
from padelcam.camera import Camera
from padelcam.court import LENGTH_M, NET_Y, WIDTH_M
from padelcam.hits import Player, load_positions
from padelcam.pose import WRISTS, Poses

OUTLINE_PX = 15.0  # our court's side walls are widened by this in the picture
WEAK_EXTENT_PX = 100.0
WEAK_PEAK = 0.55
WRIST_REACH = 0.3  # box heights from a wrist
WRIST_CONF = 0.3  # wrists the pose model is less sure of are not used
POSE_NEAR_S = 0.3  # pose samples this close in time count
FEET_BAND = 0.8  # the bottom band of a box: from this share of its height
FEET_BELOW = 1.08  # down to this
FEET_SIDE = 0.15  # the box widened by this share of its width on each side
FEET_SHARE = 0.7
FEET_SPREAD = 0.1  # relative height in the box
FEET_MIN_POINTS = 3
PAUSE_MARGIN_S = 1.0
MIN_RALLY_S = 1.2
PAUSE_REACH = 0.5  # box heights from one of our players' boxes
EDGE = 0.05  # share of the picture's width or height
SEE_THROUGH_PX = 3.0  # padelcam.ball.flight.ghost down to this size of our ball
BOUNCE_POINTS = 3  # on each side of the turn
BOUNCE_SPEED = 25.0  # px per second down, then up
BOUNCE_STEP = 500.0  # px per second, the fastest step around the turn
BOUNCE_ABOVE_PX = 15.0  # above the foot of our far wall
BOUNCE_GAP_S = 0.16  # one tracklet ends and the next starts this soon after


class Picture:
    """Our court in the picture: what lies inside it, and its near half."""

    def __init__(self, cam: Camera):
        def line(points: np.ndarray, by: int) -> np.ndarray:
            uv = cam.project(points)
            return uv[np.argsort(uv[:, by])]

        xs = np.linspace(0.0, WIDTH_M, 50)
        ys = np.linspace(0.0, LENGTH_M, 80)
        zx, zy = np.zeros_like(xs), np.zeros_like(ys)
        end_v = cam.project(
            np.array([[WIDTH_M / 2, 0.0, 0.0], [WIDTH_M / 2, LENGTH_M, 0.0]])
        )[:, 1]
        far_y = 0.0 if end_v[0] < end_v[1] else LENGTH_M
        self.far = line(np.stack([xs, np.full_like(xs, far_y), zx], 1), 0)
        self.net = line(np.stack([xs, np.full_like(xs, NET_Y), zx], 1), 0)
        self.side_a = line(np.stack([zy, ys, zy], 1), 1)
        self.side_b = line(np.stack([np.full_like(ys, WIDTH_M), ys, zy], 1), 1)

    def beyond_far(self, u: float, v: float, margin: float = 0.0) -> bool:
        """Above the foot of the far wall by more than `margin` pixels,
        between the wall's ends."""
        far = self.far
        return bool(
            far[0, 0] <= u <= far[-1, 0]
            and v < np.interp(u, far[:, 0], far[:, 1]) - margin
        )

    def inside(self, u: float, v: float) -> bool:
        """Between our side walls (OUTLINE_PX wider) and not above the far
        wall's foot."""
        if self.beyond_far(u, v):
            return False
        a = np.interp(v, self.side_a[:, 1], self.side_a[:, 0])
        b = np.interp(v, self.side_b[:, 1], self.side_b[:, 0])
        return min(a, b) - OUTLINE_PX <= u <= max(a, b) + OUTLINE_PX

    def near_half(self, u: float, v: float) -> bool:
        """Inside, and below the net's foot."""
        return self.inside(u, v) and v > np.interp(u, self.net[:, 0], self.net[:, 1])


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
        log_odds = rallies.in_play_log_odds(
            p, rallies.Model.load(model), cuts.load(cut_file)
        )
        return cls(rallies.segments(p.t, log_odds), load_positions(positions), p)


def box_gap(x: float, y: float, box) -> float:
    """How far the point is outside the box, across plus up or down, in
    box heights (0 inside)."""
    x1, y1, x2, y2 = box
    h = max(y2 - y1, 1.0)
    return (max(0.0, x1 - x, x - x2) + max(0.0, y1 - y, y - y2)) / h


class Rules:
    """The rules on one stretch (see the module text)."""

    def __init__(
        self,
        play: Play,
        cam: Camera,
        times: list[float],
        frame_of: list[int],
        people: dict[int, list[Box]],
        size: tuple[int, int],
        pieces: Sequence[Tracklet] = (),
    ):
        """`pieces`: every tracklet of the stretch, for the bounces between
        two of them (rule 5)."""
        self.play, self.times, self.frame_of, self.people = (
            play,
            times,
            frame_of,
            people,
        )
        self.picture = Picture(cam)
        self.cam = cam
        self.size = size
        self.rallies = [(a, b) for a, b in play.stretches if b - a >= MIN_RALLY_S]
        self.bounced = self._bounced_between(pieces)

    def __call__(self, t: Tracklet) -> bool:
        """True if the tracklet is not our ball."""
        return (
            self.weak(t)
            or self.pause(t)
            or self.feet(t)
            or self.see_through(t)
            or self.bounce(t)
        )

    def see_through(self, t: Tracklet) -> bool:
        """Rule 4."""
        return flight.ghost(self.cam, t, SEE_THROUGH_PX)

    def bounce(self, t: Tracklet) -> bool:
        """Rule 5."""
        if t.id in self.bounced:
            return True
        path = self._path([t])
        return any(self._turns(path, j) for j in range(len(t.frames)))

    def _path(self, pieces: Sequence[Tracklet]) -> tuple[list[int], np.ndarray]:
        """Tracker frames, and seconds, x, y as rows, of the pieces end to end."""
        frames = [i for t in pieces for i in t.frames]
        xy = np.array([p for t in pieces for p in t.xy], dtype=float)
        return frames, np.vstack([[self.times[i] for i in frames], xy.T])

    def _turns(self, path: tuple[list[int], np.ndarray], j: int) -> bool:
        """Whether the path bounces at its point j beyond our far wall,
        away from our players (rule 5)."""
        frames, (s, x, y) = path
        n = BOUNCE_POINTS
        if j < n or j + n >= len(s):
            return False
        w = slice(j - n, j + n + 1)
        if y[j] < y[w].max():
            return False
        down = np.polyfit(s[j - n : j + 1], y[j - n : j + 1], 1)[0]
        up = np.polyfit(s[j : j + n + 1], y[j : j + n + 1], 1)[0]
        if not (down > BOUNCE_SPEED and up < -BOUNCE_SPEED):
            return False
        steps = np.hypot(np.diff(x[w]), np.diff(y[w])) / np.diff(s[w])
        if steps.max() > BOUNCE_STEP:
            return False
        if not self.picture.beyond_far(x[j], y[j], BOUNCE_ABOVE_PX):
            return False
        return not self._anchored(frames[j], x[j], y[j])

    def _bounced_between(self, pieces: Sequence[Tracklet]) -> set[int]:
        """Ids of the tracklets that turn with the next one, where one ends
        and the other starts (rule 5)."""
        out: set[int] = set()
        by_start = sorted(pieces, key=lambda t: t.first)
        starts = [self.times[t.first] for t in by_start]
        for a in pieces:
            end = self.times[a.last]
            k = int(np.searchsorted(starts, end, side="right"))
            while k < len(by_start) and starts[k] <= end + BOUNCE_GAP_S:
                b = by_start[k]
                path = self._path([a, b])
                if self._turns(path, len(a.frames) - 1) or self._turns(
                    path, len(a.frames)
                ):
                    out |= {a.id, b.id}
                k += 1
        return out

    def _outside(self, t: Tracklet) -> float:
        return float(np.mean([not self.picture.inside(x, y) for x, y in t.xy]))

    def wrist(self, i: int, x: float, y: float) -> float:
        """Box heights from the point to the nearest wrist of our players, in
        pose samples within POSE_NEAR_S of tracker frame i (9 if none)."""
        P, t = self.play.poses, self.times[i]
        j = int(np.searchsorted(P.t, t))
        best = 9.0
        for k in range(max(j - 2, 0), min(j + 2, len(P.t))):
            if abs(P.t[k] - t) > POSE_NEAR_S:
                continue
            for p in range(P.B.shape[1]):
                b = P.B[k, p]
                if np.isnan(b).any():
                    continue
                h = max(b[3] - b[1], 1.0)
                for kp in WRISTS:
                    kx, ky, c = P.K[k, p, kp]
                    if c > WRIST_CONF:
                        best = min(best, float(np.hypot(kx - x, ky - y) / h))
        return best

    def weak(self, t: Tracklet) -> bool:
        """Rule 1."""
        if self._outside(t) < 0.5:
            return False
        if not (t.extent < WEAK_EXTENT_PX and float(np.mean(t.peak)) < WEAK_PEAK):
            return False
        ends = ((t.frames[0], *t.xy[0]), (t.frames[-1], *t.xy[-1]))
        return min(self.wrist(*e) for e in ends) > WRIST_REACH

    def feet(self, t: Tracklet) -> bool:
        """Rule 2."""
        if len(t.frames) < FEET_MIN_POINTS:
            return False
        rel: dict[int, list[float]] = {}
        for i, (x, y) in zip(t.frames, t.xy, strict=True):
            for pid, x1, y1, x2, y2 in self.people.get(self.frame_of[i], []):
                w, h = x2 - x1, y2 - y1
                if h <= 0:
                    continue
                ry = (y - y1) / h
                if (
                    x1 - FEET_SIDE * w <= x <= x2 + FEET_SIDE * w
                    and FEET_BAND <= ry <= FEET_BELOW
                ):
                    rel.setdefault(pid, []).append(ry)
                    break
        if not rel:
            return False
        rys = max(rel.values(), key=len)
        return (
            len(rys) >= FEET_SHARE * len(t.frames) and max(rys) - min(rys) < FEET_SPREAD
        )

    def _in_pause(self, time: float) -> bool:
        m = PAUSE_MARGIN_S
        return not any(a - m <= time <= b + m for a, b in self.rallies)

    def _at_edge(self, x: float, y: float) -> bool:
        w, h = self.size
        return (
            y <= EDGE * h or y >= (1 - EDGE) * h or x <= EDGE * w or x >= (1 - EDGE) * w
        )

    def _anchored(self, i: int, x: float, y: float) -> bool:
        players = self.play.players.get(self.frame_of[i], [])
        return any(box_gap(x, y, p.box) <= PAUSE_REACH for p in players)

    def pause(self, t: Tracklet) -> bool:
        """Rule 3."""
        if np.mean([self._in_pause(self.times[i]) for i in t.frames]) < 0.5:
            return False
        if self._outside(t) < 0.5:
            return False
        if self._at_edge(*t.xy[0]) and any(
            self.picture.near_half(x, y) for x, y in t.xy
        ):
            return False  # out of the blind zone
        ends = ((t.frames[0], *t.xy[0]), (t.frames[-1], *t.xy[-1]))
        return not any(self._anchored(*e) for e in ends)


def rejector(
    header: dict,
    rows: list,
    court: Path | None = None,
    tracks: Path | None = None,
    play: Play | None = None,
) -> Callable[[Tracklet], bool] | None:
    """The final track's `reject` for padelcam.ball.track.ball_track, from
    `padelcam ball` output (header, rows): padelcam.ball.reject's tests,
    then, with `play`, the rules here (they need the court and the
    tracks)."""
    fps = header["fps"]
    frames = [r[0] for r in rows]
    base = court_rejector(fps, court, tracks, frames)
    if play is None:
        return base
    if court is None or tracks is None:
        raise ValueError("the in-play rules need the court calibration and the tracks")
    rules = Rules(
        play,
        Camera.from_court(config.load(court)),
        [r[1] for r in rows],
        frames,
        load_boxes(tracks),
        tuple(header["frame_size"]),
        tracklets([r[2] for r in rows], fps),
    )
    return lambda t: base(t) or rules(t)
