"""What a player looks like: colour histograms of shirt and shorts.

With four people on a court, clothing tells them apart nearly always, and
it is cheap and explainable. A descriptor is two hue-saturation histograms
(shirt: 15 to 50 % of the box height, shorts: 50 to 70 %, the middle 60 %
of the width) over foreground pixels only. Foreground means "differs from
the clean plate": with a fixed camera, anything that looks like the empty
court at that spot is court, so the blue turf between a player's arm and
body does not count, while a navy shirt does.

Achromatic pixels (low saturation or very dark) have no meaningful hue and
go into four brightness bins instead (black, dark, grey, white), so a black
shirt and a white one differ as much as red and blue. Histograms are
compared with the Hellinger distance (0 same, 1 disjoint), shirt weighted
over shorts.
"""

from __future__ import annotations

import cv2
import numpy as np

H_BINS, S_BINS, V_BINS = 12, 3, 4
PART_DIM = H_BINS * S_BINS + V_BINS
DIM = 2 * PART_DIM
PARTS = ((0.15, 0.50), (0.50, 0.70))  # shirt, shorts, as fractions of height
PART_WEIGHT = (0.7, 0.3)
CHROMA_S = 50  # saturation below this: achromatic
CHROMA_V = 45  # brightness below this: achromatic (too dark for hue)
FG_DIFF = 40  # summed |BGR - plate| above this: foreground
MIN_PIXELS = 60  # fewer foreground pixels in a part: no descriptor


def _part_hist(hsv: np.ndarray, fg: np.ndarray) -> np.ndarray | None:
    """Hue-saturation histogram of the foreground pixels of one part of a box, or None
    if too few."""
    h, s, v = hsv[..., 0][fg], hsv[..., 1][fg], hsv[..., 2][fg]
    if len(h) < MIN_PIXELS:
        return None
    chroma = (s >= CHROMA_S) & (v >= CHROMA_V)
    # Soft hue binning on the circle: each vote is split between the two
    # nearest bin centres, so 179 (red) and 0 (red) meet, and a colour on a
    # bin edge does not flip between bins from frame to frame.
    f = h[chroma].astype(np.float32) * H_BINS / 180.0 - 0.5
    lo = np.floor(f)
    w_hi = f - lo
    lo = lo.astype(int) % H_BINS
    hi = (lo + 1) % H_BINS
    sb = np.minimum(
        (s[chroma].astype(int) - CHROMA_S) * S_BINS // (256 - CHROMA_S), S_BINS - 1
    )
    vb = np.minimum(v[~chroma].astype(int) * V_BINS // 256, V_BINS - 1)
    out = np.zeros(PART_DIM, np.float32)
    np.add.at(out, lo * S_BINS + sb, 1.0 - w_hi)
    np.add.at(out, hi * S_BINS + sb, w_hi)
    np.add.at(out, H_BINS * S_BINS + vb, 1.0)
    return out / out.sum()


def describe(
    frame: np.ndarray, plate: np.ndarray | None, xyxy: tuple[int, int, int, int]
) -> np.ndarray | None:
    """Descriptor of the person in `xyxy`, or None when too little of them
    is visible (a box cut by the frame, a person behind another)."""
    x1, y1, x2, y2 = xyxy
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 30:
        return None
    cx1, cx2 = max(0, int(x1 + 0.2 * bw)), min(w, int(x2 - 0.2 * bw))
    parts = []
    for a, b in PARTS:
        py1, py2 = max(0, int(y1 + a * bh)), min(h, int(y1 + b * bh))
        if py2 - py1 < 3 or cx2 - cx1 < 3:
            return None
        crop = frame[py1:py2, cx1:cx2]
        if plate is not None:
            diff = np.abs(crop.astype(np.int16) - plate[py1:py2, cx1:cx2]).sum(axis=2)
            fg = diff > FG_DIFF
        else:
            fg = np.ones(crop.shape[:2], bool)
        hist = _part_hist(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), fg)
        if hist is None:
            return None
        parts.append(hist)
    return np.concatenate(parts)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Weighted Hellinger distance between two descriptors, 0 to 1."""
    d = 0.0
    for k, wgt in enumerate(PART_WEIGHT):
        pa = a[k * PART_DIM : (k + 1) * PART_DIM]
        pb = b[k * PART_DIM : (k + 1) * PART_DIM]
        bc = float(np.sum(np.sqrt(pa * pb)))
        d += wgt * np.sqrt(max(0.0, 1.0 - bc))
    return d


def mean(descs: list[np.ndarray]) -> np.ndarray:
    """Average of descriptors, still a pair of normalised histograms."""
    m = np.mean(np.stack(descs), axis=0)
    for k in range(len(PARTS)):
        part = m[k * PART_DIM : (k + 1) * PART_DIM]
        part /= max(part.sum(), 1e-9)
    return m.astype(np.float32)


def encode(d: np.ndarray) -> np.ndarray:
    """Compact form, as the tracks sidecar stores it: each bin a byte, 0..255."""
    return np.round(d * 255).astype(np.uint8)


def decode(v: np.ndarray) -> np.ndarray:
    """The descriptor back from its compact form (`encode`)."""
    d = np.asarray(v, np.float32) / 255
    for k in range(len(PARTS)):
        part = d[k * PART_DIM : (k + 1) * PART_DIM]
        part /= max(part.sum(), 1e-9)
    return d
