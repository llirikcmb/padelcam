"""Which tracklets are not our ball in play, before the tracker chooses."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from padelcam import config
from padelcam.ball import flight
from padelcam.ball.carried import carried
from padelcam.ball.track import Tracklet
from padelcam.files import read_boxes
from padelcam.geometry.camera import Camera


def rejector(
    fps: float,
    court: Path | None = None,
    tracks: Path | None = None,
    frames: list[int] | None = None,
) -> Callable[[Tracklet], bool] | None:
    """A test for padelcam.ball.track.ball_track's `reject`, from what is
    at hand: with the court calibration, balls of other courts (a 3D
    flight outside our walls, or too faint for as near as they would have
    to be) and reflections in the glass (see-through where our ball would
    be near); with the players' tracks (`padelcam track` output; `frames`
    gives the video frame of each frame index of the ball candidates),
    balls carried by a player. None if neither is given."""
    tests: list[Callable[[Tracklet], bool]] = []
    if court is not None:
        cam = Camera.from_court(config.load(court))
        tests.append(lambda t: flight.outside(cam, t, fps) is True)
        tests.append(lambda t: flight.faint_and_near(cam, t))
        tests.append(lambda t: flight.ghost(cam, t))
    if tracks is not None:
        if frames is None:
            raise ValueError("tracks need the video frame of each tracker frame")
        boxes = read_boxes(tracks)
        tests.append(lambda t: carried(t, frames, boxes) is True)
    if not tests:
        return None
    return lambda t: any(test(t) for test in tests)
