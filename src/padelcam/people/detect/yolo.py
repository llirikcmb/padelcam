"""Ultralytics backends: YOLO11 detection and ByteTrack tracking.

`YoloDetector` wraps one ultralytics YOLO model (.pt). Only the classes in
`DetectorConfig.classes` are kept (person by default). `ByteTracker` wraps
the ultralytics ByteTrack implementation that ships with YOLO. Imported
only by the factories in `padelcam.people.detect`, so torch loads when a detector
is created, not when the package is imported.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers import BYTETracker
from ultralytics.utils import events as _ul_events

from padelcam.config import DetectorConfig, TrackerConfig
from padelcam.people.detect.base import Detections, Track

# ultralytics posts usage events to Google Analytics by default; a tool
# that processes a club's recordings talks to nothing outside the machine.
_ul_events.events.enabled = False

log = logging.getLogger(__name__)


def _pick_device(wanted: str) -> str:
    if wanted != "auto":
        return wanted
    return "0" if torch.cuda.is_available() else "cpu"


class YoloDetector:
    """The people detector: an Ultralytics YOLO model."""

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        self.half = cfg.half and self.device != "cpu"
        self.model = YOLO(cfg.model)
        self.names: dict[int, str] = self.model.names
        log.info(
            "detector %s on %s, imgsz %d, fp16=%s",
            cfg.model,
            self.device,
            cfg.imgsz,
            self.half,
        )

    def warmup(self, frame_hw: tuple[int, int] | None = None) -> None:
        h, w = frame_hw or (1080, 1920)
        self.detect(np.zeros((h, w, 3), dtype=np.uint8))

    def detect(self, frame: np.ndarray) -> Detections:
        # ultralytics' hints cover every way to call it: a list of Results here
        results: Any = self.model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=self.cfg.classes,
            device=self.device,
            quantize="fp16" if self.half else None,
            verbose=False,
        )
        boxes = results[0].boxes
        return Detections(
            xyxy=boxes.xyxy.cpu().numpy().astype(np.float32),
            conf=boxes.conf.cpu().numpy().astype(np.float32),
            cls=boxes.cls.cpu().numpy().astype(int),
        )


class ByteTracker:
    """The tracker: Ultralytics' ByteTrack."""

    def __init__(self, cfg: TrackerConfig, names: dict[int, str]) -> None:
        args = cfg.model_dump(exclude={"backend"})
        self._tracker = BYTETracker(SimpleNamespace(**args))
        self._names = names

    def update(self, det: Detections) -> list[Track]:
        # BYTETracker reads .conf, .xywh and .cls as numpy arrays and indexes
        # the object with boolean masks; Detections supports both.
        out = self._tracker.update(det)
        tracks = []
        for row in out:  # x1, y1, x2, y2, track_id, conf, cls, det_index
            x1, y1, x2, y2, tid, conf, cls = row[:7]
            tracks.append(
                Track(
                    id=int(tid),
                    label=self._names.get(int(cls), str(int(cls))),
                    conf=float(conf),
                    xyxy=(int(x1), int(y1), int(x2), int(y2)),
                )
            )
        return tracks
