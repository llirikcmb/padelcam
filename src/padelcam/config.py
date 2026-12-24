"""Schema of court_<match>.json: one calibration per camera.

Written by tools/court_editor.py (rough, clicked) and refined by
`padelcam fit-court` (padelcam.geometry.calib); read by the pipeline.
Pixels refer to the full frame of the recording the still was taken from;
`frame_size` is kept so a recording of another size is refused instead of
silently misplaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, model_validator

from padelcam.geometry import court, lens
from padelcam.geometry.lens import Lens

Point = tuple[float, float]


class LensModel(BaseModel):
    """Radial distortion of the camera (padelcam.geometry.lens), fitted once per
    camera from straight floor lines; zero for a camera that needs none."""

    k1: float = 0.0
    k2: float = 0.0
    # Distortion centre in raw pixels; None means the frame centre.
    cx: float | None = None
    cy: float | None = None


class CourtConfig(BaseModel):
    """One camera's calibration: clicked court points, lens model and the fit report."""

    # Which recording the still came from and its frame size (width, height).
    source: str
    frame_size: tuple[int, int]
    # Named image points of court.KNOWN_POINTS, in *raw* pixels of the full
    # frame, exactly as clicked; the lens model is applied when fitting.
    points: dict[str, Point] = Field(min_length=court.MIN_POINTS)
    lens: LensModel = LensModel()
    # Where the still was taken (seconds into the recording), for the record.
    still_at_s: float | None = None
    # Player labels P1..P4 may be given names for one recording (with consent).
    names: dict[str, str] = {}
    # Written by `padelcam fit-court`: RMS in px of each court feature
    # against the model on the clean plate, the calibration's quality report.
    fit_rms: dict[str, float] = {}

    @model_validator(mode="after")
    def _check_points(self) -> CourtConfig:
        unknown = [k for k in self.points if k not in court.KNOWN_POINTS]
        if unknown:
            raise ValueError(f"unknown point(s): {', '.join(unknown)}")
        w, h = self.frame_size
        for k, (x, y) in self.points.items():
            if not (0 <= x <= w and 0 <= y <= h):
                raise ValueError(f"point {k} = ({x}, {y}) is outside the frame")
        return self

    def lens_model(self) -> Lens:
        w, h = self.frame_size
        cx = w / 2 if self.lens.cx is None else self.lens.cx
        cy = h / 2 if self.lens.cy is None else self.lens.cy
        return lens.Lens(self.lens.k1, self.lens.k2, cx, cy, float(w))

    def homography(self) -> court.Homography:
        """Fit from the clicked points, undistorted with the lens model."""
        ln = self.lens_model()
        und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in self.points.items()}
        return court.Homography.fit(und)


def load(path: Path | str) -> CourtConfig:
    return CourtConfig.model_validate(json.loads(Path(path).read_text()))


def save(cfg: CourtConfig, path: Path | str) -> None:
    Path(path).write_text(cfg.model_dump_json(indent=2) + "\n")


class DetectorConfig(BaseModel):
    """The people detector (YOLO)."""

    backend: str = "ultralytics"  # key in padelcam.people.detect.DETECTORS
    # yolo11s: the far players are 80 to 100 px tall and yolo11n loses them
    # about twice as often (measured on match A, docs/measurements.md).
    model: str = "models/yolo11s.pt"  # `make models` downloads it
    # Players far from a back-wall camera are about 90 px tall at 1080p;
    # 960 keeps them well above the size YOLO11n starts missing people at.
    imgsz: int = Field(default=960, ge=320)
    # Low on purpose: ByteTrack starts tracks only above new_track_thresh
    # and uses the weak detections to keep existing tracks alive.
    conf: float = Field(default=0.1, gt=0, lt=1)
    classes: list[int] = [0]  # COCO person
    half: bool = True
    device: str = "auto"  # "auto", "cpu", "0", ...


class TrackerConfig(BaseModel):
    """ByteTrack settings."""

    backend: str = "bytetrack"  # key in padelcam.people.detect.TRACKERS
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 60  # frames a lost track is kept, at processing fps
    match_thresh: float = 0.8
    fuse_score: bool = True


class PlayersConfig(BaseModel):
    """Who counts as a player: see padelcam.people.players."""

    # A foot point this far outside the 10 x 20 m court still counts (the
    # box bottom is not exactly the feet). Small on purpose: a corridor with
    # people in it often runs right behind the side glass.
    margin_m: float = Field(default=0.7, ge=0)
    # The same behind the back walls, where nobody can stand at all: only
    # box noise. Spectators seated right behind the back glass of match B
    # map 0.3 to 1.7 m behind it (their legs are hidden by the kickboard).
    back_margin_m: float = Field(default=0.2, ge=0)
    # Players step out through the openings next to the net posts; within
    # this distance of the net line the side margin is opening_m instead.
    opening_m: float = Field(default=2.0, ge=0)
    # A player already labelled is followed this far outside the side walls
    # (flagged off court) so that a ball played or fetched outside through
    # the doors at the net does not cost them their label. Behind the back
    # walls, where nobody goes, only `follow_behind_m` for box noise.
    outside_m: float = Field(default=4.0, ge=0)
    follow_behind_m: float = Field(default=0.5, ge=0)
    # No new label within this distance of a net post: posts and bags
    # leaned against them are detected as people (matches A and B).
    post_radius_m: float = Field(default=0.6, ge=0)
    # A track needs this confidence before it may take a player slot; an
    # assigned player is followed at any confidence.
    min_conf: float = Field(default=0.35, ge=0, le=1)
    # A lost player keeps their label this long before the slot is freed.
    hold_s: float = Field(default=5.0, ge=0)
    # A new track takes over a held slot if it appears within this distance
    # of where the player was last seen, plus speed_mps for every second
    # lost. The same reach decides that an alive track has jumped to another
    # person (a tracker swap) and must not be followed.
    handover_m: float = Field(default=2.0, gt=0)
    speed_mps: float = Field(default=4.0, ge=0)
    # Seconds of clean boxes a track's own height is remembered from, for
    # placing the feet when they are hidden.
    height_memory_s: float = Field(default=3.0, gt=0)


class BallConfig(BaseModel):
    """Ball candidates (padelcam.ball.detect)."""

    # WASB fine-tuned on matches A and C2 (configs/ball_train.json); the
    # tennis weights it started from stay in models/wasb/wasb_tennis.pth.tar
    weights: str = "models/wasb/wasb_padel_ac2.pth.tar"
    # kept low on purpose: the tracker chooses, and a weak peak on a
    # blurred ball is often the only sign of it
    threshold: float = Field(default=0.3, gt=0, lt=1)
    half: bool = True
    # torch.compile the network: about twice as fast, the same heatmaps up
    # to rounding; compiling takes a minute or two on a machine's first run
    compile: bool = True
    # a window of three frames starts every stride-th frame: 1 (every frame
    # in three windows, averaged) to 3 (each frame in one)
    stride: int = Field(default=1, ge=1, le=3)


class HitsConfig(BaseModel):
    """Hits (padelcam.play.hits)."""

    pose_weights: str = "models/yolo11s-pose.pt"
    # made by `padelcam hits-train`: a picture-only model and one with sound
    model: str = "models/hits.pkl"


class RalliesConfig(BaseModel):
    """Rallies (padelcam.play.rallies)."""

    # pose samples this far apart; the in-play model is trained on one step
    step_s: float = Field(default=0.25, gt=0)
    # made by `padelcam rallies-train`
    model: str = "models/inplay.pkl"


class Settings(BaseModel):
    """Processing settings; `configs/settings.json` overrides the defaults."""

    processing_fps: float = Field(default=25.0, gt=0)
    # people are detected on every n-th processed frame (padelcam.people.tracking)
    people_every: int = Field(default=2, ge=1)
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    players: PlayersConfig = PlayersConfig()
    ball: BallConfig = BallConfig()
    hits: HitsConfig = HitsConfig()
    rallies: RalliesConfig = RalliesConfig()


def load_settings(path: Path | str | None) -> Settings:
    if path is None or not Path(path).exists():
        return Settings()
    return Settings.model_validate(json.loads(Path(path).read_text()))
