"""A ball carried by a player is not a ball in play.

A tracklet that stays inside one player's box and barely moves relative
to it is something the player carries: the ball in a hand or a pocket
before a serve, a logo on a shirt, a racket's frame. A ball in flight
crosses a box in a few frames, and the serve toss leaves it upwards, so
both move against the box and are kept.

Position relative to a box is (x - x1) / w, (y - y1) / h; the spread is
the diagonal of the range of that over the tracklet.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from padelcam.ball.track import Tracklet

MARGIN = 0.15  # a box is widened by this share of its size on every side
MIN_INSIDE = 0.8  # share of the tracklet's points in the same player's box
MAX_SPREAD = 0.25  # relative movement still counted as carried

Box = tuple[int, float, float, float, float]  # track id, x1, y1, x2, y2


def load_boxes(path: Path) -> dict[int, list[Box]]:
    """frame -> person boxes, from `padelcam track` output."""
    out: dict[int, list[Box]] = {}
    with open(path) as f:
        next(f)  # header
        for line in f:
            r = json.loads(line)
            out[r["frame"]] = [
                (int(b[0]), *map(float, b[1:5]))
                for b in r["tracks"]
                if b[6] == "person"
            ]
    return out


def holder(
    x: float, y: float, boxes: list[Box], margin: float = MARGIN
) -> tuple[int, float, float] | None:
    """The box the point is in (the one it is most central to, if several):
    (track id, relative x, relative y)."""
    best = None
    for pid, x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        if (
            x1 - margin * w <= x <= x2 + margin * w
            and y1 - margin * h <= y <= y2 + margin * h
        ):
            d = abs(x - (x1 + x2) / 2) / w
            if best is None or d < best[0]:
                best = (d, pid, (x - x1) / w, (y - y1) / h)
    return None if best is None else best[1:]


def carried(
    t: Tracklet, frame_of: list[int], boxes: dict[int, list[Box]]
) -> bool | None:
    """True if the tracklet moves with one player. frame_of maps the
    tracklet's frame indices to video frames; None if no boxes cover it."""
    if not any(frame_of[i] in boxes for i in t.frames):
        return None
    held = [
        holder(x, y, boxes.get(frame_of[i], []))
        for i, (x, y) in zip(t.frames, t.xy, strict=True)
    ]
    ids = Counter(h[0] for h in held if h is not None)
    if not ids:
        return False
    pid, n = ids.most_common(1)[0]
    if n < MIN_INSIDE * len(held):
        return False
    rel = np.array([h[1:] for h in held if h is not None and h[0] == pid])
    spread = float(np.hypot(*(rel.max(axis=0) - rel.min(axis=0))))
    return spread < MAX_SPREAD
