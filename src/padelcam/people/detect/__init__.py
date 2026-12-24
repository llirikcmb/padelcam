"""Detection and tracking behind two small protocols.

`make_detector` and `make_tracker` pick the implementation named by the
settings and import it on demand. Default: ultralytics YOLO11 + ByteTrack
(AGPL-3.0, which is why this repository is AGPL too).
"""

from __future__ import annotations

from importlib import import_module

from padelcam.config import DetectorConfig, TrackerConfig
from padelcam.people.detect.base import Detections, Detector, Track, Tracker

DETECTORS = {"ultralytics": "padelcam.people.detect.yolo:YoloDetector"}
TRACKERS = {"bytetrack": "padelcam.people.detect.yolo:ByteTracker"}


def _load(table: dict[str, str], kind: str, name: str):
    try:
        module, cls = table[name].split(":")
    except KeyError:
        known = ", ".join(sorted(table))
        raise ValueError(f"unknown {kind} backend {name!r}; known: {known}") from None
    return getattr(import_module(module), cls)


def make_detector(cfg: DetectorConfig) -> Detector:
    return _load(DETECTORS, "detector", cfg.backend)(cfg)


def make_tracker(cfg: TrackerConfig, names: dict[int, str]) -> Tracker:
    return _load(TRACKERS, "tracker", cfg.backend)(cfg, names)


__all__ = [
    "Detections",
    "Detector",
    "Track",
    "Tracker",
    "make_detector",
    "make_tracker",
]
