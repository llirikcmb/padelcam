"""Fine-tune the ball network on hand labels of one match.

The labels (tools/ball_labeler.py) are sparse: one frame in every few
processed frames says where the ball is (vis 1), that there is no ball of
this court (vis 0), or that it cannot be placed (vis 2, skipped). A
training sample is a window of three processed frames that holds one
labelled frame, at any of the three positions; the loss is taken on that
frame's output map only (the other two are unlabelled), so every label
gives three samples. A vis 0 label is an all-zero target: that is what
teaches the network to ignore the ball of the next court.

Target and loss follow WASB: a binary disk of radius 2.5 px at 512 x 288
and the weighted binary cross-entropy of TrackNet (focal with gamma 2).

Frames are decoded once into a uint8 cache at the network's input size
(4 GB for 5 minutes at 30 fps), so epochs read from disk instead of
decoding 1080p video again.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from padelcam import video
from padelcam.ball import wasb
from padelcam.ball.detect import blobs
from padelcam.ball.evaluate import RADIUS_PX, Label

log = logging.getLogger(__name__)

DISK_R = 2.5  # target radius, px at the network's size
CROP_W = 288  # training crops are 288 x 288: twice as fast as whole frames
W, H = wasb.INPUT_WH


def cache_frames(path: Path, start_s: float, end_s: float, step: int, out: Path):
    """Decode every `step`-th frame into out/frames.u8 (N, H, W, 3 RGB) and
    out/index.json (frame numbers, frame size); reused if present."""
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "index.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        if m["start_s"] == start_s and m["end_s"] == end_s and m["step"] == step:
            return
    info = video.probe(path)
    n_max = int((end_s - start_s) * info.fps / step) + 2
    mm = np.lib.format.open_memmap(
        out / "frames.npy", mode="w+", dtype=np.uint8, shape=(n_max, H, W, 3)
    )
    index = []
    for fr in video.frames(path, step=step, start_s=start_s, end_s=end_s):
        small = cv2.resize(fr.image, (W, H), interpolation=cv2.INTER_AREA)
        mm[len(index)] = small[:, :, ::-1]
        index.append(fr.index)
    mm.flush()
    del mm
    meta.write_text(
        json.dumps(
            {
                "video": str(path),
                "start_s": start_s,
                "end_s": end_s,
                "step": step,
                "frame_size": [info.width, info.height],
                "frames": index,
            }
        )
    )


@dataclass(frozen=True)
class Sample:
    start: int  # first cache position of the window
    pos: int  # 0..2, which output map is labelled
    xy: tuple[float, float] | None  # ball at the network's size, or none


def samples(index: list[int], labels: dict[int, Label], scale) -> list[Sample]:
    """Every window of three cached frames that holds a labelled frame."""
    where = {f: i for i, f in enumerate(index)}
    out = []
    for f, lab in labels.items():
        if lab.vis == 2 or f not in where:
            continue
        i = where[f]
        xy = None if lab.vis == 0 else (lab.x / scale[0], lab.y / scale[1])
        for pos in range(wasb.FRAMES):
            s = i - pos
            if 0 <= s and s + wasb.FRAMES <= len(index):
                out.append(Sample(s, pos, xy))
    return out


def disk(xy: tuple[float, float] | None) -> np.ndarray:
    m = np.zeros((H, W), np.float32)
    if xy is not None:
        yy, xx = np.mgrid[0:H, 0:W]
        m[(xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= DISK_R**2] = 1.0
    return m


class Batches:
    def __init__(self, frames: np.ndarray, items: list[Sample], device, augment):
        self.frames, self.items, self.device, self.augment = (
            frames,
            items,
            device,
            augment,
        )
        self.mean = torch.tensor(wasb.MEAN, device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(wasb.STD, device=device).view(1, 1, 3, 1, 1)

    def __call__(self, batch: list[Sample], rng: np.random.Generator):
        x = np.stack([self.frames[s.start : s.start + wasb.FRAMES] for s in batch])
        y = np.stack([disk(s.xy) for s in batch])
        pos = np.array([s.pos for s in batch])
        if self.augment:
            # A square crop (the network is fully convolutional): half of
            # them around the ball when there is one, the rest anywhere.
            xs, ys = [], []
            for k, s in enumerate(batch):
                lo, hi = 0, W - CROP_W
                if s.xy is not None and rng.random() < 0.5:
                    bx = int(s.xy[0])
                    lo = min(max(lo, bx - CROP_W + 16), hi)
                    hi = max(min(hi, bx - 16), lo)
                ox = int(rng.integers(lo, hi + 1))
                xs.append(x[k, :, :, ox : ox + CROP_W])
                ys.append(y[k, :, ox : ox + CROP_W])
            x, y = np.stack(xs), np.stack(ys)
            flip = rng.random(len(batch)) < 0.5
            x[flip] = x[flip, :, :, ::-1]
            y[flip] = y[flip, :, ::-1]
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
        xt = xt.permute(0, 1, 4, 2, 3).float() / 255.0  # B, F, 3, H, W
        if self.augment:
            b = len(batch)
            gain = torch.empty(b, 1, 1, 1, 1, device=self.device).uniform_(0.8, 1.2)
            bias = torch.empty(b, 1, 1, 1, 1, device=self.device).uniform_(-0.08, 0.08)
            xt = (xt * gain + bias).clamp(0, 1)
        xt = ((xt - self.mean) / self.std).flatten(1, 2)
        yt = torch.from_numpy(np.ascontiguousarray(y)).to(self.device)
        return xt, yt, torch.from_numpy(pos).to(self.device)


def wbce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits.float()).clamp(1e-6, 1 - 1e-6)
    loss = (1 - p) ** 2 * target * torch.log(p) + p**2 * (1 - target) * torch.log(1 - p)
    return -loss.mean()


@torch.no_grad()
def validate(net, frames, val: dict[int, Label], where, scale, device, threshold):
    """On held-out labels, with the labelled frame in the middle of its
    window: found within RADIUS_PX and false share, top peak per frame."""
    net.eval()
    found = visible = reported = false = 0
    mk = Batches(frames, [], device, augment=False)
    for f, lab in val.items():
        if lab.vis == 2 or f not in where:
            continue
        i = where[f]
        if i < 1 or i + 2 > len(frames):
            continue
        x, _, _ = mk([Sample(i - 1, 1, None)], np.random.default_rng(0))
        hm = torch.sigmoid(net(x).float())[0, 1].cpu().numpy()
        bl = blobs(hm, threshold)
        hit = False
        if lab.vis == 1:
            visible += 1
        if bl:
            bx, by, _, _ = max(bl, key=lambda b: b[3])
            reported += 1
            if lab.vis == 1:
                hit = (
                    np.hypot(bx * scale[0] - lab.x, by * scale[1] - lab.y) <= RADIUS_PX
                )
                found += hit
            false += not hit
    net.train()
    return found / max(visible, 1), false / max(reported, 1)


def train(
    cache: Path,
    labels: dict[int, Label],
    weights: Path,
    out: Path,
    val_from: int | None,
    epochs: int = 8,
    batch: int = 8,
    lr: float = 2e-4,
    threshold: float = 0.3,
    seed: int = 0,
) -> None:
    """Fine-tune `weights` on `labels`; labels of frames >= `val_from` are
    held out and pick the epoch that is kept (or the last one without)."""
    meta = json.loads((cache / "index.json").read_text())
    index = meta["frames"]
    frames = np.load(cache / "frames.npy", mmap_mode="r")[: len(index)]
    fw, fh = meta["frame_size"]
    scale = (fw / W, fh / H)
    where = {f: i for i, f in enumerate(index)}
    train_l = {f: v for f, v in labels.items() if val_from is None or f < val_from}
    val_l = {f: v for f, v in labels.items() if val_from is not None and f >= val_from}
    items = samples(index, train_l, scale)
    if val_from is not None:  # no training window may reach into the held-out part
        cut = where.get(val_from, len(index))
        items = [s for s in items if s.start + wasb.FRAMES <= cut]
    log.info("%d training windows, %d held-out labels", len(items), len(val_l))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = wasb.load(weights, device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(items) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    mk = Batches(frames, items, device, augment=True)
    if val_l:
        f0, e0 = validate(net, frames, val_l, where, scale, device, threshold)
        log.info("before: held-out found %.1f%% false %.1f%%", 100 * f0, 100 * e0)
    best = -1.0
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        t0 = time.perf_counter()
        order = rng.permutation(len(items))
        total = 0.0
        for k in range(len(items) // batch):
            b = [items[j] for j in order[k * batch : (k + 1) * batch]]
            x, y, pos = mk(b, rng)
            with torch.autocast(
                device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                logits = net(x)
            sel = logits[torch.arange(len(b), device=device), pos]
            loss = wbce(sel, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        msg = f"epoch {ep + 1}/{epochs} loss {total / max(1, k + 1):.5f} ({time.perf_counter() - t0:.0f} s)"
        if val_l:
            fr, fa = validate(net, frames, val_l, where, scale, device, threshold)
            score = fr * (1 - fa)
            msg += f"  held-out found {100 * fr:.1f}% false {100 * fa:.1f}%"
            if score > best:
                best = score
                torch.save({"model_state_dict": net.state_dict()}, out)
                msg += "  *"
        else:
            torch.save({"model_state_dict": net.state_dict()}, out)
        log.info(msg)
