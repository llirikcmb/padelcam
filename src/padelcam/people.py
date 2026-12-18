"""People: the first stage, `padelcam track`.

Recording -> detections -> tracks, at `processing_fps`. This is the slow,
GPU-bound part and runs once per recording; its output goes to a tracks
file (`write_tracks` / `read_tracks`, JSON lines). Given the clean plate,
it also describes what each confident box looks like (padelcam.appearance)
while the frame is decoded anyway; descriptors go to a sidecar
`<tracks>.app.npz`, 80 bytes a box.

Which of these people are the four players is padelcam.players, from the
stored tracks: pure geometry, seconds for a match, rerun freely while
tuning. Nothing here touches the GPU except through the detector
protocol, so tests run this stage with a fake detector.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from padelcam import appearance, video
from padelcam.config import Settings
from padelcam.detect.base import Detector, Track, Tracker

log = logging.getLogger(__name__)


APP_MIN_CONF = 0.3  # boxes below this get no appearance descriptor


def track(
    path,
    settings: Settings,
    detector: Detector,
    tracker: Tracker,
    start_s: float = 0.0,
    end_s: float | None = None,
    plate: np.ndarray | None = None,
) -> Iterator[tuple[video.Frame, list[Track], float]]:
    """Yields (frame, tracks, inference ms) for every processed frame; with
    a clean plate, confident tracks carry an appearance descriptor."""
    info = video.probe(path)
    step = max(1, round(info.fps / settings.processing_fps))
    log.info(
        "%s: %.0f fps, every %d-th frame (%.1f fps processed)",
        path,
        info.fps,
        step,
        info.fps / step,
    )
    for fr in video.frames(path, step=step, start_s=start_s, end_s=end_s):
        t0 = time.perf_counter()
        det = detector.detect(fr.image)
        tracks = tracker.update(det)
        ms = (time.perf_counter() - t0) * 1000
        if plate is not None:
            for t in tracks:
                if t.conf >= APP_MIN_CONF:
                    t.desc = appearance.describe(fr.image, plate, t.xyxy)
        yield fr, tracks, ms


def sidecar(path: Path | str) -> Path:
    """The appearance descriptor file that goes with a tracks file."""
    return Path(str(path).removesuffix(".jsonl") + ".app.npz")


def write_tracks(
    path: Path | str, rows: Iterator[tuple[int, float, list[Track]]], header: dict
) -> None:
    """Write the tracks file (one JSON line per frame after a header) and, if tracks
    carry descriptors, its sidecar."""
    frames, ids, descs = [], [], []
    with open(path, "w") as f:
        f.write(json.dumps({"header": header}) + "\n")
        for index, t_s, tracks in rows:
            f.write(
                json.dumps(
                    {
                        "frame": index,
                        "t": round(t_s, 3),
                        "tracks": [
                            [t.id, *t.xyxy, round(t.conf, 3), t.label] for t in tracks
                        ],
                    }
                )
                + "\n"
            )
            for t in tracks:
                if t.desc is not None:
                    frames.append(index)
                    ids.append(t.id)
                    descs.append(np.round(t.desc * 255).astype(np.uint8))
    if descs:
        np.savez_compressed(
            sidecar(path),
            frame=np.array(frames, np.int32),
            track=np.array(ids, np.int32),
            desc=np.stack(descs),
        )


def read_tracks(path: Path | str) -> tuple[dict, list[tuple[int, float, list[Track]]]]:
    """The tracks file back: its header and (frame, t, tracks) per frame, with
    descriptors from the sidecar if there is one."""
    descs: dict[tuple[int, int], np.ndarray] = {}
    side = sidecar(path)
    if side.exists():
        z = np.load(side)
        for fi, ti, d in zip(z["frame"], z["track"], z["desc"]):
            descs[(int(fi), int(ti))] = d
    with open(path) as f:
        header = json.loads(f.readline())["header"]
        rows = []
        for line in f:
            r = json.loads(line)
            tracks = []
            for tid, x1, y1, x2, y2, conf, label in r["tracks"]:
                d = descs.get((r["frame"], tid))
                tracks.append(
                    Track(
                        tid,
                        label,
                        conf,
                        (x1, y1, x2, y2),
                        None if d is None else appearance.decode(d.tolist()),
                    )
                )
            rows.append((r["frame"], r["t"], tracks))
    return header, rows
