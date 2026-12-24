"""Ball track against hand labels (tools/ball_labeler.py, tools/ball_review.py).

What counts as the ball: a ball of this court that nobody holds, in
flight, bouncing or rolling, in play or thrown between points. A label's
vis says what is at (x, y):

    1  that ball;
    0  no such ball in the frame;
    2  a ball is there but cannot be placed: the frame is left out;
    3  a ball carried by a player (hand, pocket): a report there is false;
    4  a ball lying still: a report there counts neither way.

A frame may hold a second ball (x2, y2, vis2 with vis2 1 or 4), e.g. a
ball rolling after a fault while the next serve is in the air. Both free
balls are the ball: a report on either is found and not false.

- found: share of vis 1 frames with a ball reported within RADIUS_PX
  (of either free ball);
- false: share of reported balls (on frames that are not left out) that
  are not within RADIUS_PX of a vis 1 ball, i.e. a ball where there is
  none, a carried one, or one in the wrong place.

The same is measured for the raw detector (the candidate with the
highest peak in each frame, no tracker), to show what the tracker adds.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RADIUS_PX = 10.0


FREE, NONE, UNPLACEABLE, CARRIED, STILL = 1, 0, 2, 3, 4


@dataclass(frozen=True)
class Label:
    """The hand label of one frame: the ball (x, y, vis) and, if the labeller marked
    one, a second ball."""

    x: float | None
    y: float | None
    vis: int
    x2: float | None = None
    y2: float | None = None
    vis2: int | None = None


def load_labels(path: Path) -> dict[int, Label]:
    """frame -> Label."""

    def num(r, k, kind=float):
        v = r.get(k)
        return kind(v) if v else None

    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["frame"])] = Label(
                num(r, "x"),
                num(r, "y"),
                int(r["vis"]),
                num(r, "x2"),
                num(r, "y2"),
                num(r, "vis2", int),
            )
    return out


@dataclass
class Score:
    """How well reported balls match the hand labels."""

    visible: int = 0  # vis 1 frames
    found: int = 0  # of those, a ball within the radius
    reported: int = 0  # balls reported on frames not left out (but at a still ball)
    false: int = 0  # of those, not within the radius of a labelled ball
    errors: list[float] = field(default_factory=list)  # px, of the found ones

    @property
    def found_rate(self) -> float:
        return self.found / self.visible if self.visible else float("nan")

    @property
    def false_rate(self) -> float:
        return self.false / self.reported if self.reported else float("nan")

    @property
    def median_px(self) -> float:
        return float(np.median(self.errors)) if self.errors else float("nan")


def score(
    points: dict[int, tuple[float, float] | None],
    labels: dict[int, Label],
    radius: float = RADIUS_PX,
) -> Score:
    """Reported balls against the hand labels. `points`: frame -> reported
    ball (or None) for every processed frame; labelled frames missing from
    it are skipped."""
    s = Score()
    for frame, lab in labels.items():
        if lab.vis == UNPLACEABLE or frame not in points:
            continue
        p = points[frame]
        if lab.vis == FREE:
            s.visible += 1
        if p is None:
            continue

        def dist(x, y, p=p):
            return np.inf if x is None else float(np.hypot(p[0] - x, p[1] - y))

        d1, d2 = dist(lab.x, lab.y), dist(lab.x2, lab.y2)
        d = min(d1, d2 if lab.vis2 == FREE else np.inf)
        if lab.vis == FREE and d <= radius:  # either free ball is the ball
            s.found += 1
            s.errors.append(d)
        elif (lab.vis == STILL and d1 <= radius) or (
            lab.vis2 == STILL and d2 <= radius
        ):
            continue  # a ball lying still: neither way
        elif not (lab.vis2 == FREE and d2 <= radius):
            s.false += 1
        s.reported += 1
    return s
