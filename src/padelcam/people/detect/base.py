"""The detector and tracker contract, independent of any ML framework.

The pipeline talks to a detector through `detect(frame) -> Detections` and
to a tracker through `update(detections) -> list[Track]`. Both are
`Protocol`s: an implementation only needs the right methods, no base
class. Tests drive the pipeline with a fake detector and never import
torch; this module therefore has no heavy imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Detections:
    """Raw detector output for one frame, in full-frame pixels."""

    xyxy: np.ndarray  # (n, 4) float32
    conf: np.ndarray  # (n,)
    cls: np.ndarray  # (n,) class ids

    @property
    def xywh(self) -> np.ndarray:
        """Centre x, centre y, width, height, which is what ByteTrack wants."""
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> Detections:
        # ByteTrack splits detections into high and low confidence sets by
        # boolean indexing the object it was given.
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])

    @classmethod
    def empty(cls) -> Detections:
        return cls(
            np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        )


@dataclass
class Track:
    """One tracked person in one frame."""

    id: int
    label: str
    conf: float
    xyxy: tuple[int, int, int, int]
    # Appearance descriptor (padelcam.people.appearance), when stage 1 computed one.
    desc: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom centre of the box: where the person stands, in raw pixels."""
        x1, _, x2, y2 = self.xyxy
        return (x1 + x2) / 2, float(y2)

    @property
    def height(self) -> int:
        return self.xyxy[3] - self.xyxy[1]


class Detector(Protocol):
    """Finds people in a frame."""

    names: dict[int, str]  # class id -> name

    def warmup(self, frame_hw: tuple[int, int] | None = None) -> None: ...

    def detect(self, frame: np.ndarray) -> Detections: ...


class Tracker(Protocol):
    """Keeps state between frames of one recording."""

    def update(self, det: Detections) -> list[Track]:
        """The tracks after this frame's detections."""
        ...
