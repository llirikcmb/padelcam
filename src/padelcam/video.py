"""Offline frame source: a recording read at a chosen rate.

The pipeline is offline by design (brief, section 1): it reads a file from
start to end, optionally every n-th frame, and yields frames with their
index and timestamp. Nothing here knows about cameras or RTSP.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """Size, frame rate and length of a recording."""

    path: Path
    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


@dataclass(frozen=True)
class Frame:
    """One decoded frame."""

    index: int  # frame number in the recording
    t_s: float  # seconds from the start of the recording
    image: np.ndarray  # BGR, full size


def probe(path: Path | str) -> VideoInfo:
    """Size, frame rate and length of a recording, without decoding it."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        return VideoInfo(
            path=Path(path),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def frames(
    path: Path | str,
    step: int = 1,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[Frame]:
    """Yield every `step`-th frame between `start_s` and `end_s`.

    Seeking is by frame number, so the first frame is exact; decoding every
    frame and skipping is what keeps `step` exact as well.
    """
    if step < 1:
        raise ValueError("step must be 1 or more")
    info = probe(path)
    cap = cv2.VideoCapture(str(path))
    first = round(start_s * info.fps)
    last = info.frames if end_s is None else min(info.frames, int(end_s * info.fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    index = first
    try:
        while index < last:
            ok, image = cap.read()
            if not ok:
                break
            if (index - first) % step == 0:
                yield Frame(index=index, t_s=index / info.fps, image=image)
            index += 1
    finally:
        cap.release()


SEEK_FRAMES = 1500  # further ahead than this, seeking beats decoding through


def frames_at(path: Path | str, wanted: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """(frame, image) for the wanted frames, in order, read straight
    through (a seek costs about as much as decoding a hundred frames)."""
    cap = cv2.VideoCapture(str(path))
    pos = None
    for f in wanted:
        if pos is None or f < pos or f - pos > SEEK_FRAMES:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f
        while pos < f and cap.grab():
            pos += 1
        ok, im = cap.read()
        pos += 1
        if ok:
            yield f, im
    cap.release()


def still(path: Path | str, at_s: float) -> np.ndarray:
    """One frame at `at_s` seconds, for the calibration editor."""
    for fr in frames(path, start_s=at_s):
        return fr.image
    raise ValueError(f"no frame at {at_s} s in {path}")
