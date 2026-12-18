"""How much a ball candidate stands out from what is behind it.

A real ball is opaque: against the floor, the glass or the roof it
differs from the empty background by well over a hundred grey levels in
some colour channel once it is near enough to cover a few pixels. A
reflection in the glass is see-through and differs by a few dozen. The
background is the per-pixel median of frames a little before and after,
when a moving ball has left the spot.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

import numpy as np

OFFSETS_S = (-0.4, -0.2, 0.2, 0.4)  # background frames around the frame
SPOT_PX = 6  # look for the ball this far from the candidate
_R = SPOT_PX + 1


def contrast(
    frame: np.ndarray, background: list[np.ndarray], x: float, y: float
) -> float:
    """Largest difference (grey levels, any colour channel) between frame
    and the median of `background` within SPOT_PX of (x, y); NaN if the
    spot is not inside the frame or there is no background."""
    h, w = frame.shape[:2]
    cx, cy = round(x), round(y)
    if not background or cx < _R or cy < _R or cx + _R >= w or cy + _R >= h:
        return float("nan")
    sl = np.s_[cy - _R : cy + _R + 1, cx - _R : cx + _R + 1]
    bg = np.median(np.stack([b[sl] for b in background]), axis=0)
    d = np.abs(frame[sl].astype(np.float32) - bg).max(axis=2)
    yy, xx = np.mgrid[-_R : _R + 1, -_R : _R + 1]
    return float(d[xx**2 + yy**2 <= SPOT_PX**2].max())


class Buffer:
    """Keeps the last frames of a stream so that every processed frame can
    be compared with frames OFFSETS_S around it. Feed frames with `tap`
    (a pass-through generator), push candidate rows with `push`, and take
    finished rows (k, row, contrasts) from `ready`; `flush` at the end."""

    def __init__(self, fps: float):
        self.offs = sorted({round(o * fps) for o in OFFSETS_S} - {0})
        self.ahead = max(max(self.offs), 0)
        self.behind = max(-min(self.offs), 0)
        self.frames: dict[int, np.ndarray] = {}
        self.read = -1
        self.pending: deque[tuple[int, list]] = deque()

    def tap(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Pass the frames through, keeping the recent ones."""
        for im in images:
            self.read += 1
            self.frames[self.read] = im
            for k in [
                k for k in self.frames if k < self.read - self.ahead - self.behind - 3
            ]:
                del self.frames[k]
            yield im

    def push(self, k: int, row: list) -> None:
        """Queue the candidates of processed frame k until its later frames are read."""
        self.pending.append((k, row))

    def _done(self, k: int, row: list) -> tuple[int, list, list[float]]:
        frame = self.frames.get(k)
        bgs = [self.frames[k + o] for o in self.offs if k + o in self.frames]
        if frame is None:
            return k, row, [float("nan")] * len(row)
        return k, row, [contrast(frame, bgs, c[0], c[1]) for c in row]

    def ready(self) -> Iterator[tuple[int, list, list[float]]]:
        """(frame, candidates, their contrast) of the queued frames whose later frames
        are now read."""
        while self.pending and self.pending[0][0] + self.ahead <= self.read:
            yield self._done(*self.pending.popleft())

    def flush(self) -> Iterator[tuple[int, list, list[float]]]:
        """`ready` for whatever is left at the end of the stream."""
        while self.pending:
            yield self._done(*self.pending.popleft())
