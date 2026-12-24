import cv2
import numpy as np

from padelcam import config
from padelcam.geometry import court
from padelcam.geometry.camera import Camera


def synthetic(f=900.0, centre=(5.0, 21.0, 2.5), size=(1920, 1080)):
    """Clicked points of a camera behind the near glass looking at the far
    end, and the camera itself (court frame, z = -height)."""
    w, h = size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    C = np.array([centre[0], centre[1], -centre[2]])
    target = np.array([5.0, 6.0, 0.0])
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, -1.0])  # image x: across the court, to the right
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    t = -R @ C
    names = ["far_left", "far_right", "net_left", "net_right", "t_far", "t_near"]
    obj = np.array([[*court.KNOWN_POINTS[k], 0.0] for k in names])
    px, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, None)
    points = {k: tuple(map(float, p)) for k, p in zip(names, px.reshape(-1, 2))}
    return config.CourtConfig(source="synthetic", frame_size=size, points=points)


def test_focal_and_position_from_the_floor_alone():
    cam = Camera.from_court(synthetic())
    assert abs(cam.f - 900.0) < 1.0
    assert np.allclose(cam.centre, (5.0, 21.0, 2.5), atol=0.02)


def test_heights_project_above_the_floor():
    cam = Camera.from_court(synthetic())
    floor, top = cam.project(np.array([[5.0, 10.0, 0.0], [5.0, 10.0, 0.92]]))
    assert top[1] < floor[1]  # up in the world is up in the image
    behind = cam.project(np.array([[5.0, 30.0, 1.0]]))
    assert np.isnan(behind).all()


def test_reach_is_how_far_a_line_of_sight_stays_in_the_court():
    cam = Camera.from_court(synthetic())
    centre = cam.centre
    on_floor = np.array([[5.0, 6.0, 0.0], [-6.0, 12.0, 0.0]])  # ours; next court
    near, out = cam.reach(cam.project(on_floor), ceiling_m=10.0)
    assert abs(near - np.linalg.norm(on_floor[0] - centre)) < 0.05
    # the next court's floor is seen through our left wall, near the camera
    left_wall = centre + (on_floor[1] - centre) * (centre[0] / (centre[0] + 6.0))
    assert abs(out - np.linalg.norm(left_wall - centre)) < 0.05
