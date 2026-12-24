import numpy as np

from padelcam.ball import flight
from padelcam.ball.track import Tracklet
from padelcam.geometry.camera import Camera
from tests.test_camera import synthetic


def thrown(cam, start, velocity, fps=25.0, n=16):
    """The image track of a ball thrown from `start` (x, y, height)."""
    t = np.arange(n) / fps
    a, b = flight._basis(t)
    p = np.array([start[0], start[1], -start[2]])
    v = np.array([velocity[0], velocity[1], -velocity[2]])
    X = p + np.outer(a, v) + np.outer(b, [0, 0, 1.0])
    X[:, 2] *= -1
    uv = cam.project(X)
    return Tracklet(0, list(range(n)), [tuple(map(float, q)) for q in uv], [0.9] * n)


def test_depth_from_gravity_tells_our_ball_from_the_next_court():
    cam = Camera.from_court(synthetic())
    ours = thrown(cam, (3.0, 14.0, 1.0), (1.0, -12.0, 5.0))
    theirs = thrown(cam, (-6.0, 8.0, 1.0), (1.0, -10.0, 5.0))
    assert flight.outside(cam, ours, 25.0) is False
    assert flight.outside(cam, theirs, 25.0) is True


def test_a_short_or_still_track_is_not_judged():
    cam = Camera.from_court(synthetic())
    short = thrown(cam, (3.0, 14.0, 1.0), (1.0, -12.0, 5.0), n=5)
    still = thrown(cam, (3.0, 14.0, 0.03), (0.0, 0.0, 0.0))
    still.xy = [still.xy[0]] * len(still.xy)
    assert flight.outside(cam, short, 25.0) is None
    assert flight.outside(cam, still, 25.0) is None


def test_a_faint_ball_seen_through_the_side_glass_is_not_ours():
    cam = Camera.from_court(synthetic())
    theirs = thrown(cam, (-6.0, 8.0, 1.0), (0.0, -2.0, 1.0), n=6)
    ours = thrown(cam, (3.0, 6.0, 1.0), (0.0, -2.0, 1.0), n=6)
    theirs.mass = ours.mass = [3.0] * 6  # equally faint
    assert flight.faint_and_near(cam, theirs) is True
    assert flight.faint_and_near(cam, ours) is False  # far down our court
    theirs.mass = [15.0] * 6
    assert flight.faint_and_near(cam, theirs) is False


def test_a_see_through_blob_near_the_camera_is_a_reflection():
    cam = Camera.from_court(synthetic())
    near = thrown(cam, (5.0, 17.0, 1.0), (0.0, -3.0, 1.0), n=8)
    far = thrown(cam, (3.0, 3.0, 1.0), (0.0, 2.0, 1.0), n=8)
    near.contrast = far.contrast = [40.0] * 8
    assert flight.ghost(cam, near) is True
    assert flight.ghost(cam, far) is False  # too small out there to tell
    near.contrast = [170.0] * 8
    assert flight.ghost(cam, near) is False
    near.contrast = [float("nan")] * 8  # written before contrast existed
    assert flight.ghost(cam, near) is False


def test_a_path_kept_inside_our_court_fits_only_our_ball():
    cam = Camera.from_court(synthetic())
    for start, fits in (((3.0, 14.0, 1.0), True), ((-6.0, 8.0, 1.0), False)):
        tr = thrown(cam, start, (1.0, -11.0, 5.0))
        t = np.asarray(tr.frames, float) / 25.0
        uv = cam.lens.undistort(np.asarray(tr.xy))[: flight.WINDOW]
        rms = flight.fit_inside(cam, t[: flight.WINDOW], uv)
        assert (rms < 0.5) if fits else (rms > flight.MAX_RMS_PX)
