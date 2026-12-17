"""Ball candidates per frame from a heatmap network (WASB).

The network sees three consecutive frames at 512 x 288 and returns a
heatmap for each; every frame is seen in three windows (as the last, the
middle and the first frame), and its three heatmaps are averaged, which
is steadier than WASB's own step of three at three times the compute (the
network is small; decoding the video costs more). Peaks above `threshold`
become candidates with the heatmap mass as score; choosing the ball among
them is the tracker's job (padelcam.ball.track).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from padelcam.ball import wasb


@dataclass
class Candidate:
    x: float  # px in the full frame
    y: float
    score: float  # heatmap mass of the blob
    peak: float  # heatmap maximum in the blob


def blobs(hm: np.ndarray, threshold: float) -> list[tuple[float, float, float, float]]:
    """(x, y, mass, peak) of each connected region above threshold, in
    heatmap pixels, weighted centre."""
    if hm.max() <= threshold:
        return []
    n, labels = cv2.connectedComponents((hm > threshold).astype(np.uint8))
    out = []
    for m in range(1, n):
        ys, xs = np.nonzero(labels == m)
        w = hm[ys, xs]
        out.append(
            (
                float((xs * w).sum() / w.sum()),
                float((ys * w).sum() / w.sum()),
                float(w.sum()),
                float(w.max()),
            )
        )
    return out


class BallDetector:
    def __init__(
        self,
        weights,
        device: str | None = None,
        threshold: float = 0.5,
        half: bool = True,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.net = wasb.load(weights, self.device)
        self.half = half and self.device.type == "cuda"
        if self.half:
            self.net.half()
        self.threshold = threshold
        mean = torch.tensor(wasb.MEAN, device=self.device).view(3, 1, 1)
        std = torch.tensor(wasb.STD, device=self.device).view(3, 1, 1)
        self._norm = (mean, std)

    def _prep(self, image: np.ndarray) -> torch.Tensor:
        small = cv2.resize(image, wasb.INPUT_WH, interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(small[:, :, ::-1].copy()).to(self.device)
        t = t.permute(2, 0, 1).float() / 255.0
        mean, std = self._norm
        return (t - mean) / std

    @torch.no_grad()
    def heatmaps(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Averaged heatmap (288 x 512, 0..1) for every frame, in order.
        The first and last frames are padded by repeating them."""
        window: deque[torch.Tensor] = deque(maxlen=wasb.FRAMES)
        acc: dict[int, list[np.ndarray]] = {}
        k = -1
        last = None

        def run(base: int):
            x = torch.cat(list(window)).unsqueeze(0)
            if self.half:
                x = x.half()
            hm = torch.sigmoid(self.net(x).float())[0].cpu().numpy()
            for j in range(wasb.FRAMES):
                acc.setdefault(base + j, []).append(hm[j])

        for k, image in enumerate(images):
            t = self._prep(image)
            last = t
            if k == 0:
                window.extend([t, t])  # frame 0 also as frames -2, -1
            window.append(t)
            run(k - 2)
            done = k - 2
            if done >= 0:
                yield np.mean(acc.pop(done), axis=0)
            acc.pop(done - 1, None)
        if last is None:
            return
        for pad in range(2):  # the last frame repeated, to finish k-1 and k
            window.append(last)
            run(k - 1 + pad)
            if k - 1 + pad >= 0:  # a one-frame video has no frame k - 1
                yield np.mean(acc.pop(k - 1 + pad), axis=0)

    def detect(self, images: Iterable[np.ndarray]) -> Iterator[list[Candidate]]:
        """Candidates for every frame, in full-frame pixels."""
        scale = None
        for image, hm in _tee_shape(images, self.heatmaps):
            if scale is None:
                h, w = image
                scale = (w / wasb.INPUT_WH[0], h / wasb.INPUT_WH[1])
            yield [
                Candidate(x * scale[0], y * scale[1], s, p)
                for x, y, s, p in blobs(hm, self.threshold)
            ]


def _tee_shape(images: Iterable[np.ndarray], fn):
    """Pairs (frame shape (h, w), fn output) without keeping the frames."""
    shapes: deque[tuple[int, int]] = deque()

    def feed():
        for im in images:
            shapes.append(im.shape[:2])
            yield im

    for out in fn(feed()):
        yield shapes.popleft(), out


def read_candidates(path) -> tuple[dict, list[tuple[int, float, list[tuple]]]]:
    """Output of `padelcam ball`: header and (frame, t, [(x, y, score,
    peak, contrast)]) per processed frame; contrast (None where unknown)
    is missing in files written before it was added."""
    import json

    with open(path) as f:
        header = json.loads(f.readline())["header"]
        rows = []
        for line in f:
            r = json.loads(line)
            rows.append((r["frame"], r["t"], [tuple(c) for c in r["c"]]))
    return header, rows
