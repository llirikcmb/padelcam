"""Player pose from YOLO11s-pose: COCO key points of a player, found on a
crop around their box scaled so the player is about 256 px tall (far
players are 80 to 100 px tall in the frame, too small to pose whole).
`sample` poses all four players at a fixed step through a stretch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam.video import frames_at

PLAYERS = ("P1", "P2", "P3", "P4")
# COCO key points
NOSE, L_SH, R_SH, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
WRISTS = (L_WRIST, R_WRIST)
SHOULDERS = (L_SH, R_SH)  # same order as WRISTS
CROP_H = 256.0  # the player's box is scaled to this height
# crops run in half precision: key points within half a pixel of full
# precision (95 % of them, match A), in four fifths of the time
PRECISION = 16


def crop(model, im, box):
    """COCO key points (x, y, confidence; frame pixels) of the player in
    `box`, or None."""
    import cv2

    H, W = im.shape[:2]
    x1, y1, x2, y2 = box
    h = y2 - y1
    pad = 0.6 * h
    cx0, cy0 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    cx1, cy1 = min(W, int(x2 + pad)), min(H, int(y2 + 0.2 * h))
    part = im[cy0:cy1, cx0:cx1]
    if part.size == 0 or h <= 0:
        return None
    s = CROP_H / h
    part = cv2.resize(part, None, fx=s, fy=s)
    r = model.predict(
        part,
        imgsz=max(part.shape[:2]) // 32 * 32 + 32,
        quantize=PRECISION,
        verbose=False,
    )[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return None
    boxes = r.boxes.xyxy.cpu().numpy() / s + [cx0, cy0, cx0, cy0]
    iou = [_iou(bx, box) for bx in boxes]
    j = int(np.argmax(iou))
    if iou[j] < 0.3:
        return None
    kp = r.keypoints.data.cpu().numpy()[j].copy()
    kp[:, 0] = kp[:, 0] / s + cx0
    kp[:, 1] = kp[:, 1] / s + cy0
    return kp


def _iou(a, b) -> float:
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class Poses:
    """Every player's pose, sampled through a stretch of video."""

    t: np.ndarray  # (n,) seconds
    frame: np.ndarray  # (n,)
    K: np.ndarray  # (n, 4, 17, 3) key points: x, y (frame pixels), confidence
    B: np.ndarray  # (n, 4, 4) boxes
    XY: np.ndarray  # (n, 4, 2) court metres
    step_s: float

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path, t=self.t, frame=self.frame, K=self.K, B=self.B, XY=self.XY,
            step_s=self.step_s,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path | str) -> Poses:
        d = np.load(path)
        return cls(d["t"], d["frame"], d["K"], d["B"], d["XY"], float(d["step_s"]))


def sample(
    positions: Path | str,
    video: Path | str,
    model_path: Path | str,
    step_s: float = 0.25,
) -> Poses:
    """Pose every player every step_s through the positions' stretch."""
    from ultralytics import YOLO

    with open(positions) as f:
        rows = [r for r in map(json.loads, f) if "players" in r]
    times = np.array([r["t"] for r in rows])
    grid = np.arange(times[0], times[-1], step_s) if len(rows) else np.zeros(0)
    picks = np.clip(np.searchsorted(times, grid), 0, max(len(rows) - 1, 0))
    picks = [
        int(i - 1) if i > 0 and abs(times[i - 1] - g) <= abs(times[i] - g) else int(i)
        for i, g in zip(picks, grid, strict=True)
    ]
    n = len(picks)
    K = np.full((n, 4, 17, 3), np.nan, np.float32)
    B = np.full((n, 4, 4), np.nan, np.float32)
    XY = np.full((n, 4, 2), np.nan, np.float32)
    want: dict[int, list[int]] = {}
    for j, i in enumerate(picks):
        want.setdefault(rows[i]["frame"], []).append(j)
    model = YOLO(str(model_path))
    for frame, im in frames_at(video, sorted(want)):
        for j in want[frame]:
            players = rows[picks[j]]["players"]
            for p, name in enumerate(PLAYERS):
                pl = players.get(name)
                if not pl:
                    continue
                B[j, p] = pl["box"]
                XY[j, p] = pl["xy_m"]
                kp = crop(model, im, tuple(pl["box"]))
                if kp is not None:
                    K[j, p] = kp
    return Poses(
        times[picks] if n else np.zeros(0),
        np.array([rows[i]["frame"] for i in picks], int),
        K,
        B,
        XY,
        step_s,
    )
