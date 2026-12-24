"""Who is at the ball, and the hits nobody saw.

The hitter is the player whose box (widened by half its height) holds
the ball; if several do, the one with the smallest box, the furthest
from the camera: the near players' tall boxes cover much of the far
court in the image, while a ball inside a far player's small box is
almost always at that player. Where players of both halves are at the
ball, the pose decides: the one whose wrist is nearest it.

A ball that comes back from a player it was not seen at was hit there
(`unseen`); near players who step out of the picture at a side are held
just outside it (`fill_edges`), short absences are drawn in (`fill_holes`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from padelcam.ball.events import GAP, START, Event
from padelcam.ball.track import BallPoint, at, xy_at
from padelcam.files import Player
from padelcam.geometry.court import NET_Y
from padelcam.people.serves import MATE_DEPTH_M, RECEIVER_DEPTH_M, SERVER_DEPTH_M

REACH = 0.5  # box heights around a box that still count as at the player
HOLE_S = 0.5  # a player's box missing this long is filled in (see fill_holes)
EDGE_X = 0.02  # frame widths from a side edge: a box there runs out of the picture
EDGE_HOLD_S = 10.0  # a player out of the picture at a side is held this long
EDGE_W = 0.4  # width of the box put outside the edge, box heights

UNSEEN = "unseen"  # Event.kind of a hit inferred where the ball came back
# from a player it was not seen at (see `unseen`)
BACK_S = 1.0  # how far back a ball that reappears is followed
BACK_POINTS = 6  # seen points after it reappears, for the arc
# a hidden hit sends the ball away: not a bounce, a catch or a lob (see unseen)
AWAY_H = 0.14  # frame heights the ball flies from the hit in the BACK_S after it
EDGE_H = 0.075  # frame heights from the border where the ball leaves the picture
CROWD = 2  # hidden hits closer than BACK_S to more others are a ball rattling about


@dataclass
class HitCandidate:
    """A break in the ball's path that may be a hit, with its hitter and features."""

    event: Event
    frame: int  # video frame
    t: float
    hitter: Player | None
    features: dict[str, float] = field(default_factory=dict)
    options: list[Player] = field(default_factory=list)  # everyone at the ball
    pose: dict = field(default_factory=dict)  # name -> step -> (key points, box height)

    def player(self) -> Player:
        """The hitter, of a candidate known to have one."""
        if self.hitter is None:
            raise ValueError(f"no hitter at frame {self.frame}")
        return self.hitter


def _between[T: tuple[float, ...]](p: T, q: T, a: float) -> T:
    """The point (or box) `a` of the way from p to q."""
    return cast(T, tuple(u + (v - u) * a for u, v in zip(p, q, strict=True)))


def fill_holes(
    positions: dict[int, list[Player]], frames: list[int], fps: float
) -> dict[int, list[Player]]:
    """The positions with each player's short absences filled in: a box
    missing for up to HOLE_S between two of the player's boxes on the
    same half (hidden behind another player, lost in a swing) is drawn
    between them. A hit is often just there."""
    hole = round(HOLE_S * fps)
    out = {f: list(ps) for f, ps in positions.items()}
    seen: dict[str, list[tuple[int, Player]]] = {}
    for k, f in enumerate(frames):
        for p in positions.get(f, []):
            seen.setdefault(p.name, []).append((k, p))
    for rows in seen.values():
        for (k0, p0), (k1, p1) in itertools.pairwise(rows):
            if not 1 < k1 - k0 <= hole + 1 or p0.near != p1.near:
                continue
            for k in range(k0 + 1, k1):
                a = (k - k0) / (k1 - k0)
                box = _between(p0.box, p1.box, a)
                xy = _between(p0.xy, p1.xy, a)
                out.setdefault(frames[k], []).append(Player(p0.name, box, p0.near, xy))
    return out


def fill_edges(
    positions: dict[int, list[Player]],
    frames: list[int],
    fps: float,
    width: int,
) -> dict[int, list[Player]]:
    """The positions with the near players who stepped out of the picture
    at a side: a box at the left or right edge that vanishes and comes
    back at the same edge within EDGE_HOLD_S. Meanwhile the player stands
    just outside the picture, and a ball hit at that edge is theirs. Their
    box is put outside the edge (`off`), EDGE_W box heights wide, as tall
    as the taller of the boxes either side (one is often cut by the
    border), its bottom between theirs."""
    hold, edge = round(EDGE_HOLD_S * fps), EDGE_X * width
    out = {f: list(ps) for f, ps in positions.items()}
    seen: dict[str, list[tuple[int, Player]]] = {}
    for k, f in enumerate(frames):
        for p in positions.get(f, []):
            seen.setdefault(p.name, []).append((k, p))

    def side(p: Player) -> int:
        return -1 if p.box[0] <= edge else 1 if p.box[2] >= width - edge else 0

    for rows in seen.values():
        for (k0, p0), (k1, p1) in itertools.pairwise(rows):
            s0 = side(p0)
            if not 1 < k1 - k0 <= hold + 1 or not s0 or s0 != side(p1):
                continue
            if not (p0.near and p1.near):
                continue
            h = max(p0.box[3] - p0.box[1], p1.box[3] - p1.box[1])
            x1 = -EDGE_W * h if s0 < 0 else float(width)
            for k in range(k0 + 1, k1):
                a = (k - k0) / (k1 - k0)
                bottom = p0.box[3] + (p1.box[3] - p0.box[3]) * a
                xy = _between(p0.xy, p1.xy, a)
                box = (x1, bottom - h, x1 + EDGE_W * h, bottom)
                out.setdefault(frames[k], []).append(
                    Player(p0.name, box, True, xy, off=True)
                )
    return out


def at_ball(players: Iterable[Player], x: float, y: float) -> list[Player]:
    """Players whose box, widened by REACH box heights, holds the ball;
    those in the picture first, then the smallest box (furthest from the
    camera) first."""
    out = []
    for p in players:
        x1, y1, x2, y2 = p.box
        m = REACH * (y2 - y1)
        if x1 - m <= x <= x2 + m and y1 - m <= y <= y2 + m:
            out.append(p)
    return sorted(out, key=lambda p: (p.off, p.box[3] - p.box[1]))


def hitter(players: Iterable[Player], x: float, y: float) -> Player | None:
    """The player at the ball (see the module text), or None."""
    near = at_ball(players, x, y)
    return near[0] if near else None


def serving(players: Iterable[Player], name: str) -> bool:
    """The players stand as the rules have them for a serve by `name`:
    the server behind their service line, the partner at the net, the
    receivers deep on the other half (those in view)."""
    players = list(players)
    me = next((p for p in players if p.name == name), None)
    if me is None or abs(me.xy[1] - NET_Y) < SERVER_DEPTH_M:
        return False
    mates = [p for p in players if p.near == me.near and p.name != name]
    rcv = [p for p in players if p.near != me.near]
    return (
        bool(rcv)
        and all(abs(p.xy[1] - NET_Y) <= MATE_DEPTH_M for p in mates)
        and all(abs(p.xy[1] - NET_Y) >= RECEIVER_DEPTH_M for p in rcv)
    )


def unseen(
    evs: list[Event],
    track: list[BallPoint | None],
    frames: list[int],
    positions: dict[int, list[Player]],
    fps: float,
    frame_size: tuple[int, int],
) -> list[Event]:
    """Hits nobody saw: a ball that reappears after a gap is followed back
    along its arc (a quadratic through its first seen points) into the
    gap; where that arc passes closest to a player, relative to the
    player's size, within REACH, the player probably hit it. The gap is
    one a track starts after (START) or one the track bridges but whose
    arcs do not join (GAP): a hit hidden behind another player.

    The arcs also break where the ball is out of sight for other reasons,
    so a hidden hit must send the ball away: AWAY_H of the frame height in
    the BACK_S after it, not a ball bounced on the floor before a serve,
    caught, or knocking about a corner. A ball that leaves the picture at
    an edge and comes back at one (a lob over the top, a bounce off the
    glass behind the camera) was hit by nobody there, and a run of hidden
    hits close together (CROWD) is a ball rattling about the glass."""
    out = []
    back = round(BACK_S * fps)
    edge = EDGE_H * frame_size[1]
    for e in evs:
        k1: int | None
        if e.kind == START:
            k1 = e.k
        elif e.kind == GAP:  # its k is inside the gap: the ball comes back after it
            k1 = next((j for j in range(e.k + 1, len(track)) if _seen(track, j)), None)
        else:
            continue
        if k1 is None:
            continue
        ks = [j for j in range(k1, min(len(track), k1 + back)) if _seen(track, j)][
            :BACK_POINTS
        ]
        if len(ks) < 4:
            continue
        t = np.asarray(ks, float) - k1
        c = np.polyfit(t, xy_at(track, ks), 2)
        best = None
        for j in range(k1 - 1, max(-1, k1 - back), -1):
            if _seen(track, j):
                break  # back at the ball we saw: not a hidden hit
            bx, by = (float(np.polyval(c[:, i], j - k1)) for i in range(2))
            for pl in positions.get(frames[j], []):
                x1, y1, x2, y2 = pl.box
                h = y2 - y1
                dx = max(x1 - bx, 0.0, bx - x2)
                dy = max(y1 - by, 0.0, by - y2)
                d = math.hypot(dx, dy) / h
                if d <= REACH and (best is None or d < best[0]):
                    best = (d, j, bx, by)
        if best is None:
            continue
        _, j, x, y = best
        after = [
            at(track, q)
            for q in range(k1, min(len(track), k1 + back))
            if _seen(track, q)
        ]
        if max(math.hypot(b.x - x, b.y - y) for b in after) < AWAY_H * frame_size[1]:
            continue  # the ball stays at the player
        k0 = next((q for q in range(k1 - 1, -1, -1) if _seen(track, q)), None)
        if k0 is not None and all(
            _from_edge(at(track, q), frame_size) < edge for q in (k0, k1)
        ):
            continue  # out of the picture and back
        v = 2 * c[0] * (j - k1) + c[1]
        out.append(Event(j, x, y, None, (float(v[0]), float(v[1])), UNSEEN))
    return [e for e in out if sum(abs(o.k - e.k) <= back for o in out) <= CROWD]


def _seen(track: list[BallPoint | None], k: int) -> bool:
    """Whether the ball was seen at track index k (not filled in)."""
    p = track[k]
    return p is not None and p.seen


def _from_edge(b: BallPoint, frame_size: tuple[int, int]) -> float:
    """Pixels from the ball to the nearest border of the picture."""
    w, h = frame_size
    return min(b.x, b.y, w - b.x, h - b.y)
