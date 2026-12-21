"""Ball candidates per frame from a heatmap network (WASB).

The network sees three consecutive frames at 512 x 288 and returns a
heatmap for each. A window starts every `stride`-th frame: at stride 1
every frame is seen in three windows (as the last, the middle and the
first frame) and its three heatmaps are averaged, steadier than WASB's
own stride of three at three times the compute. Peaks above `threshold`
become candidates with the heatmap mass as score; choosing the ball among
them is the tracker's job (padelcam.ball.track).
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from padelcam import video as vid
from padelcam.ball import wasb

log = logging.getLogger(__name__)
COMPILE_MODE = "max-autotune-no-cudagraphs"  # torch.compile; see BallDetector


@dataclass
class Candidate:
    """A place in one frame where the network sees a ball."""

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
    """The ball network (WASB) over a stream of frames: heatmaps, then candidates."""

    def __init__(
        self,
        weights,
        device: str | None = None,
        threshold: float = 0.5,
        half: bool = True,
        compile: bool = False,
        stride: int = 1,
    ) -> None:
        """`compile`: also compile the network (torch.compile, on the GPU
        only): about twice as fast again, for a minute or two of compiling
        on the first run of a machine (cached after); if compiling fails,
        the network runs as it is."""
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.half = half and self.device.type == "cuda"
        self.net = wasb.for_inference(wasb.load(weights, self.device), self.half)
        if compile and self.device.type == "cuda":
            self.net = _Compiled(self.net)
        if not 1 <= stride <= wasb.FRAMES:
            raise ValueError(f"stride must be 1 to {wasb.FRAMES}")
        self.stride = stride
        self.threshold = threshold
        mean = torch.tensor(wasb.MEAN, device=self.device).view(3, 1, 1)
        std = torch.tensor(wasb.STD, device=self.device).view(3, 1, 1)
        self._norm = (mean, std)

    def _prep(self, image: np.ndarray) -> torch.Tensor:
        """One frame as the network wants it: resized (unless `small`
        already did), RGB, normalised."""
        t = torch.from_numpy(small(image)[:, :, ::-1].copy()).to(self.device)
        t = t.permute(2, 0, 1).float() / 255.0
        mean, std = self._norm
        return (t - mean) / std

    @torch.no_grad()
    def heatmaps(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Averaged heatmap (288 x 512, 0..1) for every frame, in order: of
        the windows of three frames that start every `stride`-th frame,
        those that cover it (three at stride 1, one at stride 3). Frames
        before the first and after the last repeat them."""
        n = wasb.FRAMES
        stride = self.stride
        seen: dict[int, torch.Tensor] = {}  # the frames a window may still need
        acc: dict[int, list[np.ndarray]] = {}
        sent = 0  # frames yielded
        nxt = 0  # the next window starts at this frame
        k = -1

        def run(base: int, last: int):
            x = torch.cat([seen[min(max(base + j, 0), last)] for j in range(n)])
            x = x.unsqueeze(0)
            if self.half:
                x = x.half()
            x = x.contiguous(memory_format=torch.channels_last)
            hm = torch.sigmoid(self.net(x).float())[0].cpu().numpy()
            for j in range(n):
                acc.setdefault(base + j, []).append(hm[j])

        for k, image in enumerate(images):
            seen[k] = self._prep(image)
            seen.pop(k - n, None)
            base = k - (n - 1)  # the window that ends at this frame
            if base % stride == 0:
                run(base, k)
            nxt = base // stride * stride + stride
            while sent < nxt and sent <= k:  # no later window covers it
                yield np.mean(acc.pop(sent), axis=0)
                sent += 1
            for j in [j for j in acc if j < sent]:  # before the first frame
                del acc[j]
        if k < 0:
            return
        for base in range(nxt, k + 1):  # windows past the last frame
            if base % stride == 0:
                run(base, k)
        while sent <= k:
            yield np.mean(acc.pop(sent), axis=0)
            sent += 1

    def detect(
        self, images: Iterable[np.ndarray], frame_wh: tuple[int, int] | None = None
    ) -> Iterator[list[Candidate]]:
        """Candidates for every frame, in full-frame pixels. Frames already
        made `small` need the full frame's (width, height) as `frame_wh`."""
        scale = None
        if frame_wh is not None:
            scale = (frame_wh[0] / wasb.INPUT_WH[0], frame_wh[1] / wasb.INPUT_WH[1])
        for image, hm in _tee_shape(images, self.heatmaps):
            if scale is None:
                h, w = image
                scale = (w / wasb.INPUT_WH[0], h / wasb.INPUT_WH[1])
            yield [
                Candidate(x * scale[0], y * scale[1], s, p)
                for x, y, s, p in blobs(hm, self.threshold)
            ]


def small(image: np.ndarray) -> np.ndarray:
    """A frame at the network's input size (as it is if it already is)."""
    if image.shape[1::-1] == wasb.INPUT_WH:
        return image
    return cv2.resize(image, wasb.INPUT_WH, interpolation=cv2.INTER_AREA)


class _Compiled:
    """A network compiled on its first call (torch.compile, COMPILE_MODE),
    run as it is if compiling fails."""

    def __init__(self, net: torch.nn.Module):
        self.net = net
        self.compiled = torch.compile(net, mode=COMPILE_MODE)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.compiled is not None:
            try:
                return self.compiled(x)
            except Exception as e:  # noqa: BLE001 - any failure: run it as it is
                log.warning("ball network not compiled (%s); running it as it is", e)
                self.compiled = None
        return self.net(x)


def _tee_shape(images: Iterable[np.ndarray], fn):
    """Pairs (frame shape (h, w), fn output) without keeping the frames."""
    shapes: deque[tuple[int, int]] = deque()

    def feed():
        for im in images:
            shapes.append(im.shape[:2])
            yield im

    for out in fn(feed()):
        yield shapes.popleft(), out


def read_header(path) -> dict:
    """The header of `padelcam ball` output (video, fps, weights, ...)."""
    import json

    with open(path) as f:
        return json.loads(f.readline())["header"]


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


def run(
    video: Path | str,
    out: Path | str,
    weights: Path | str,
    threshold: float,
    half: bool,
    step: int,
    start_s: float = 0.0,
    end_s: float | None = None,
    compile: bool = False,
    frames: Iterable[vid.Frame] | None = None,
    stride: int = 1,
) -> tuple[int, int, float]:
    """`padelcam ball`: candidates of every `step`-th frame, each with its
    contrast against the frames around it (padelcam.ball.contrast), one
    JSON line per frame after a header. Frames processed, frames with a
    candidate, and the frame rate they stand for. `frames`: those frames
    already decoded (see video.share)."""
    import json
    import math

    from padelcam.ball.contrast import OFFSETS_S, Buffer

    det = BallDetector(
        weights, threshold=threshold, half=half, compile=compile, stride=stride
    )
    info = vid.probe(video)
    fps = info.fps / step
    stamps: list[tuple[int, float]] = []
    buf = Buffer(fps)

    smalls: deque[np.ndarray] = deque()

    if frames is None:
        frames = vid.frames(video, step=step, start_s=start_s, end_s=end_s)

    def images():  # decoded and made small in a thread of their own
        for fr, sm in vid.prefetch(frames, lambda fr: small(fr.image)):
            stamps.append((fr.index, fr.t_s))
            smalls.append(sm)
            yield fr.image

    def small_images():  # the full frames go to the contrast buffer
        for _ in buf.tap(images()):
            yield smalls.popleft()

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    n = seen = 0
    with open(out, "w") as f:
        header = {
            "video": str(video),
            "frame_size": [info.width, info.height],
            "fps": fps,
            "weights": str(weights),
            "threshold": threshold,
            "stride": stride,
            "contrast_offsets_s": list(OFFSETS_S),
        }
        f.write(json.dumps({"header": header}) + "\n")

        def write(done):
            nonlocal n, seen
            for k, cands, contrast in done:
                index, t_s = stamps[k]
                n += 1
                seen += bool(cands)
                row = [
                    [
                        round(c.x, 1),
                        round(c.y, 1),
                        round(c.score, 2),
                        round(c.peak, 3),
                        None if math.isnan(v) else round(v),
                    ]
                    for c, v in zip(cands, contrast, strict=True)
                ]
                f.write(
                    json.dumps({"frame": index, "t": round(t_s, 3), "c": row}) + "\n"
                )

        frame_wh = (info.width, info.height)
        for k, cands in enumerate(det.detect(small_images(), frame_wh)):
            buf.push(k, [(c.x, c.y, c) for c in cands])
            write((k, [c for *_, c in row], v) for k, row, v in buf.ready())
        write((k, [c for *_, c in row], v) for k, row, v in buf.flush())
    return n, seen, fps
