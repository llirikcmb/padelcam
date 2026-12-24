import cv2
import numpy as np
import pytest

from padelcam.geometry import calib, court
from padelcam.geometry.court import Homography
from padelcam.geometry.lens import Lens

SIZE = (960, 540)
# A back-wall view at half resolution: the far half and the near service
# line are visible, the near corners are not (like match A and match B).
TRUE_PTS = {
    "far_left": (330.0, 140.0),
    "far_right": (640.0, 138.0),
    "net_left": (215.0, 215.0),
    "net_right": (760.0, 212.0),
    "t_near": (485.0, 420.0),
    "service_near_left": (20.0, 410.0),
    "service_near_right": (945.0, 405.0),
}


def render(hom: Homography, lens: Lens) -> np.ndarray:
    """Blue turf inside the court, green grass outside, 8 cm white lines
    (5 cm paint is under 2 px at the far end of a half-size frame)."""
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w]
    raw = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float)
    m = hom.to_metres(lens.undistort(raw))
    x, y = m[:, 0], m[:, 1]
    inside = (x >= 0) & (x <= court.WIDTH_M) & (y >= 0) & (y <= court.LENGTH_M)
    img = np.empty((h * w, 3), np.uint8)
    img[:] = (60, 130, 70)  # grass (BGR)
    img[inside] = (170, 95, 40)  # blue turf
    line = np.zeros(len(x), bool)
    for yl in (court.SERVICE_FAR_Y, court.SERVICE_NEAR_Y):
        line |= (np.abs(y - yl) < 0.04) & (x >= 0) & (x <= court.WIDTH_M)
    line |= (
        (np.abs(x - 5) < 0.04)
        & (y >= court.SERVICE_FAR_Y)
        & (y <= court.SERVICE_NEAR_Y)
    )
    img[line & inside] = (235, 235, 235)
    img = img.reshape(h, w, 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


@pytest.fixture(scope="module")
def scene():
    lens = Lens(-0.25, 0.0, SIZE[0] / 2, SIZE[1] / 2, float(SIZE[0]))
    und = {k: tuple(lens.undistort(np.array(p))[0]) for k, p in TRUE_PTS.items()}
    hom = Homography.fit(und)
    return hom, lens, render(hom, lens)


def test_sample_finds_lines_and_edges(scene):
    hom, lens, img = scene
    s = calib.sample(img, hom, lens, half=12)
    rep = calib.report(s, hom, lens)
    for name in (
        "service_far",
        "service_near",
        "centre",
        "wall_left",
        "wall_right",
        "wall_far",
    ):
        assert rep[name]["n"] > 30, name
        assert rep[name]["rms_px"] < 1.0, (name, rep[name])
    assert "wall_near" not in rep  # out of frame


def test_fit_recovers_lens_and_homography_from_a_rough_start(scene):
    hom, lens, img = scene
    rng = np.random.default_rng(3)
    rough = {
        k: (x + rng.normal(0, 8), y + rng.normal(0, 8))
        for k, (x, y) in TRUE_PTS.items()
    }
    start = Homography.fit(rough)  # no lens model at all
    res = calib.fit(img, start, Lens.none(SIZE))
    assert abs(res.lens.k1 - lens.k1) < 0.05
    got = calib.points_in_frame(res.hom, res.lens, SIZE)
    # the model's own points: seven hand-written ones over-determine it
    true = calib.points_in_frame(hom, lens, SIZE)
    assert set(got) == set(true)
    for name, (x, y) in true.items():
        assert np.hypot(got[name][0] - x, got[name][1] - y) < 1.0, name
    assert res.rms < 1.0


def test_fit_with_fixed_lens_keeps_it(scene):
    hom, lens, img = scene
    res = calib.fit(img, hom, lens, fix_lens=True)
    assert (res.lens.k1, res.lens.k2) == (lens.k1, lens.k2)


def test_fit_refuses_a_start_that_misses_everything(scene):
    _, _, img = scene
    far_off = Homography.fit({k: (x + 300, y - 200) for k, (x, y) in TRUE_PTS.items()})
    with pytest.raises(ValueError, match="too far off"):
        calib.fit(img, far_off, Lens.none(SIZE))


def test_measure_flags_a_moved_camera(scene):
    hom, lens, img = scene

    def median_px(image):
        s = calib.sample(image, hom, lens, half=15)
        return float(np.median(np.abs(calib.residuals(s, hom, lens))))

    assert median_px(img) < 0.5
    knocked = np.roll(img, (6, -5), axis=(0, 1))  # the camera moved a little
    assert median_px(knocked) > 3.0
