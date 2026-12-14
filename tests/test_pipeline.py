import json
from typing import ClassVar

import cv2
import numpy as np
import pytest

from padelcam import appearance, config, pipeline, players
from padelcam.detect.base import Detections, Track
from tests.test_players import GEO, HOM


class FakeDetector:
    names: ClassVar[dict[int, str]] = {0: "person"}

    def __init__(self, boxes):
        self.boxes = boxes

    def warmup(self, frame_hw=None):
        pass

    def detect(self, frame):
        boxes = np.array(self.boxes, np.float32).reshape(-1, 4)
        return Detections(
            boxes, np.full(len(boxes), 0.9, np.float32), np.zeros(len(boxes), int)
        )


class PassTracker:
    """Gives every box a stable id by its order; enough to test the plumbing."""

    def update(self, det):
        return [
            Track(i + 1, "person", float(c), tuple(int(v) for v in b))
            for i, (b, c) in enumerate(zip(det.xyxy, det.conf))
        ]


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "c.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
    for _ in range(10):
        w.write(np.zeros((1080, 1920, 3), np.uint8))
    w.release()
    return path


def test_track_writes_and_reads_back(clip, tmp_path):
    fx, fy = HOM.to_pixels(np.array([[3.0, 6.0]]))[0]
    bx, by = HOM.to_pixels(np.array([[-4.0, 6.0]]))[0]  # bench
    boxes = [(fx - 30, fy - 150, fx + 30, fy), (bx - 30, by - 150, bx + 30, by)]
    settings = config.Settings(processing_fps=5)  # every 2nd frame of a 10 fps clip
    out = tmp_path / "t.jsonl"
    rows = (
        (fr.index, fr.t_s, tr)
        for fr, tr, _ in pipeline.track(
            clip, settings, FakeDetector(boxes), PassTracker()
        )
    )
    pipeline.write_tracks(out, rows, {"frame_size": [1920, 1080]})
    header, back = pipeline.read_tracks(out)
    assert not pipeline.sidecar(out).exists()  # no plate, no descriptors
    assert header["frame_size"] == [1920, 1080]
    assert len(back) == 5 and [r[0] for r in back] == [0, 2, 4, 6, 8]
    assert back[0][2][0].xyxy == tuple(int(v) for v in boxes[0])

    assigned, roster, _ = players.assign(
        [(t, tr) for _, t, tr in back], GEO, config.PlayersConfig()
    )
    assert list(assigned[0]) == ["P1"]
    assert np.allclose(assigned[0]["P1"].xy_m, (3.0, 6.0), atol=0.1)
    assert roster.log == []


def test_settings_defaults_and_file(tmp_path):
    assert config.load_settings(None).detector.imgsz == 960
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"processing_fps": 10, "detector": {"imgsz": 640}}))
    s = config.load_settings(p)
    assert (s.processing_fps, s.detector.imgsz, s.tracker.track_buffer) == (10, 640, 60)


def test_track_with_a_plate_stores_descriptors(clip, tmp_path):
    fx, fy = HOM.to_pixels(np.array([[3.0, 6.0]]))[0]
    box = (fx - 30, fy - 150, fx + 30, fy)
    # the clip is black; paint nothing, describe against a grey plate so the
    # whole box counts as foreground
    plate = np.full((1080, 1920, 3), 128, np.uint8)
    settings = config.Settings(processing_fps=5)
    out = tmp_path / "t.jsonl"
    rows = (
        (fr.index, fr.t_s, tr)
        for fr, tr, _ in pipeline.track(
            clip, settings, FakeDetector([box]), PassTracker(), plate=plate
        )
    )
    pipeline.write_tracks(out, rows, {"frame_size": [1920, 1080]})
    assert pipeline.sidecar(out).exists()
    _, back = pipeline.read_tracks(out)
    d = back[0][2][0].desc
    assert d is not None and d.shape == (appearance.DIM,)
    assert d[appearance.PART_DIM - 4] > 0.9  # black shirt: darkest grey bin
