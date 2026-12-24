"""Edit cuts: where a recording jumps from one moment to another.

Some uploads are edited: the dead time between points is cut out, and the
next point starts with every player somewhere else. Across a cut nothing
about motion holds, so the roster and the identity labelling must not take
"a player cannot be 12 m from where they stood a moment ago" there.

The camera is fixed, so a cut does not change the picture much: the hall
stays, only the players (a few percent of the frame) are elsewhere. The
mean change over the frame barely moves at a cut where only two small far
players jump, and encoder refreshes (keyframes, periodic quality steps)
move it as much. What separates them is the share of pixels that change a
lot: at a cut whole bodies vanish in one place and appear in another
(1.9 to 4.4 % of the frame in match C), while play changes only the edges
of moving players and the ball (0.1 to 0.2 % in A and B), and an encoder
refresh changes everything a little. A cut is a frame whose share is
above MIN_SHARE and MIN_RATIO times the median of its neighbours. A
camera knock or an exposure step also changes a few percent of the
pixels, but along every edge in the hall (37 % of a 16 x 9 grid's cells
in A), not in a few bodies (10 to 19 % at C's cuts): a cut also keeps
the change within MAX_SPREAD of the cells.

A cut where only far players move (half a percent of the frame) is
missed; the labelling then has its usual tools, colour and the serve rules,
and may leave a few seconds unlabelled.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from padelcam.media import video

WIDTH = 480  # px, frames are compared at this width
LEVEL = 25  # grey levels: a pixel that changes more counts as changed
MIN_SHARE = 0.015  # of the frame
MIN_RATIO = 4.0  # times the median share of the neighbouring frames
WINDOW = 12  # frames each side for that median
GRID = (16, 9)  # cells across, down
CELL_SHARE = 0.02  # a cell with more changed pixels counts as changed
MAX_SPREAD = 0.25  # of the cells: more is the camera, not the players


def _small(image: np.ndarray) -> np.ndarray:
    """A frame reduced for comparison: small, grey and blurred."""
    h, w = image.shape[:2]
    g = cv2.cvtColor(
        cv2.resize(image, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.int16)


def change(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    """(share of pixels that changed by more than LEVEL, share of grid
    cells with more than CELL_SHARE changed) between two small frames."""
    m = np.abs(cur - prev) > LEVEL
    gw, gh = GRID
    h, w = m.shape[0] // gh, m.shape[1] // gw
    cells = m[: h * gh, : w * gw].reshape(gh, h, gw, w).mean(axis=(1, 3))
    return float(m.mean()), float(np.mean(cells > CELL_SHARE))


def find(
    times: Sequence[float], shares: Sequence[float], spreads: Sequence[float]
) -> list[float]:
    """Cut times (the first frame after each cut) from per-frame change,
    shares[i] and spreads[i] being change() from frame i-1 to frame i."""
    s = np.asarray(shares, dtype=float)
    out = []
    for i in range(1, len(s)):
        if s[i] < MIN_SHARE or spreads[i] > MAX_SPREAD:
            continue
        around = np.r_[s[max(1, i - WINDOW) : i], s[i + 1 : i + 1 + WINDOW]]
        base = float(np.median(around)) if around.size else 0.0
        if s[i] >= MIN_RATIO * max(base, 1e-4):
            out.append(float(times[i]))
    return out


def detect(
    path: Path | str,
    start_s: float = 0.0,
    end_s: float | None = None,
    frames: Iterable[video.Frame] | None = None,
) -> list[float]:
    """Cut times in a recording, every frame compared with the one before.
    `frames`: every frame of that stretch, already decoded (see video.share)."""
    times: list[float] = []
    shares: list[float] = []
    spreads: list[float] = []
    prev = None
    if frames is None:
        frames = video.frames(path, start_s=start_s, end_s=end_s)
    for fr, cur in video.prefetch(frames, lambda fr: _small(fr.image)):
        share, spread = (0.0, 0.0) if prev is None else change(prev, cur)
        times.append(fr.t_s)
        shares.append(share)
        spreads.append(spread)
        prev = cur
    return find(times, shares, spreads)


def frame_starts(times: Sequence[float], cuts: Iterable[float]) -> set[int]:
    """Indices of the first frame at or after each cut, in a list of frame
    times (which may be sparser than the video's)."""
    t = np.asarray(times, dtype=float)
    out = set()
    for c in cuts:
        i = int(np.searchsorted(t, c - 1e-3))
        if 0 < i < len(t):
            out.add(i)
    return out


def save(
    path: Path | str,
    cuts: list[float],
    video: Path | str,
    start: float,
    end: float | None,
) -> None:
    """`padelcam cuts` output: the cut times with where they were looked for."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "video": str(video),
        "start": start,
        "end": end,
        "cuts": [round(t, 3) for t in cuts],
    }
    Path(path).write_text(json.dumps(rec, indent=1) + "\n")


def load(path: Path | str | None) -> list[float]:
    """Cut times from `padelcam cuts` output; none without a file."""
    return json.loads(Path(path).read_text())["cuts"] if path else []
