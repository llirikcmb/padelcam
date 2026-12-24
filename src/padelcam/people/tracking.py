"""People: the first stage, `padelcam track`.

Recording -> detections -> tracks, at `processing_fps`; the detector and
tracker see every `people_every`-th of those frames, and the boxes in the
frames between are drawn in a straight line from the box before to the
box after (a player moves a few centimetres in a 30th of a second; the
ball, which does not, has its own stage). This is the slow, GPU-bound part and runs once per recording; its output goes to a tracks
file (padelcam.files, JSON lines). Given the clean plate,
it also describes what each confident box looks like (padelcam.people.appearance)
while the frame is decoded anyway; descriptors go to a sidecar
`<tracks>.app.npz`, 80 bytes a box.

Which of these people are the four players is padelcam.people.players, from the
stored tracks: pure geometry, seconds for a match, rerun freely while
tuning. Nothing here touches the GPU except through the detector
protocol, so tests run this stage with a fake detector.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator

import numpy as np

from padelcam.config import Settings
from padelcam.media import video
from padelcam.people import appearance
from padelcam.people.detect.base import Detector, Track, Tracker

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
    frames: Iterable[video.Frame] | None = None,
) -> Iterator[tuple[video.Frame, list[Track], float]]:
    """Yields (frame, tracks, inference ms) for every processed frame; with
    a clean plate, confident tracks carry an appearance descriptor.
    `frames`: the frames to process, already decoded (see video.share);
    by default every frame at settings.processing_fps from `path`."""
    info = video.probe(path)
    step = max(1, round(info.fps / settings.processing_fps))
    log.info(
        "%s: %.0f fps, every %d-th frame (%.1f fps processed)",
        path,
        info.fps,
        step,
        info.fps / step,
    )
    if frames is None:
        frames = video.frames(path, step=step, start_s=start_s, end_s=end_s)
    every = settings.people_every

    def described(fr: video.Frame, tracks: list[Track], ms: float):
        if plate is not None:
            for t in tracks:
                if t.conf >= APP_MIN_CONF:
                    t.desc = appearance.describe(fr.image, plate, t.xyxy)
        return fr, tracks, ms

    between: list[video.Frame] = []  # frames since the last detection
    last: list[Track] = []
    for k, (fr, _) in enumerate(video.prefetch(frames)):  # decoded in a thread
        if k % every:
            between.append(fr)
            continue
        t0 = time.perf_counter()
        det = detector.detect(fr.image)
        tracks = tracker.update(det)
        ms = (time.perf_counter() - t0) * 1000
        for j, mid in enumerate(between, 1):
            yield described(mid, interpolate(last, tracks, j / (len(between) + 1)), 0.0)
        yield described(fr, tracks, ms)
        between, last = [], tracks
    for mid in between:  # after the last detection: its boxes held
        yield described(mid, interpolate(last, last, 0.0), 0.0)


def interpolate(a: list[Track], b: list[Track], w: float) -> list[Track]:
    """Tracks a fraction `w` of the way from frame a's to frame b's: those
    in both, boxes and confidences in a straight line."""
    after = {t.id: t for t in b}
    out = []
    for t in a:
        u = after.get(t.id)
        if u is None:
            continue
        x1, y1, x2, y2 = (
            round((1 - w) * p + w * q) for p, q in zip(t.xyxy, u.xyxy, strict=True)
        )
        box = (x1, y1, x2, y2)
        out.append(Track(t.id, t.label, (1 - w) * t.conf + w * u.conf, box))
    return out
