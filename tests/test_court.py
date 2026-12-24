import json

import numpy as np
import pytest

from padelcam import config
from padelcam.geometry import court, lens

# The camera geometry of the PadelTracker100 broadcast view (its fixed
# homography applied to the court corners), as a realistic calibration.
BROADCAST = {
    "far_left": (582.8, 317.9),
    "far_right": (1340.8, 314.8),
    "near_left": (224.2, 945.7),
    "near_right": (1705.7, 946.2),
}
BROADCAST_SERVICE = {
    "service_far_left": (552.5, 370.9),
    "service_far_right": (1371.5, 367.9),
    "service_near_left": (317.3, 782.7),
    "service_near_right": (1610.6, 781.6),
}


def test_fit_from_corners_round_trips():
    hom = court.Homography.fit(BROADCAST)
    px = hom.to_pixels(np.array([[5.0, 10.0]]))[0]
    assert 900 < px[0] < 1020 and 500 < px[1] < 560  # net centre, mid frame
    back = hom.to_metres(px[None])[0]
    assert np.allclose(back, [5.0, 10.0], atol=1e-6)


def test_service_lines_reproject_within_brief_tolerance():
    hom = court.Homography.fit(BROADCAST)
    errors = hom.reprojection_errors(BROADCAST_SERVICE)
    assert max(errors.values()) < 10.0


def test_fit_without_near_corners_uses_other_points():
    full = court.Homography.fit(BROADCAST)
    pts = {
        k: tuple(full.to_pixels(np.array([v]))[0])
        for k, v in court.KNOWN_POINTS.items()
    }
    for k in ("near_left", "near_right"):
        del pts[k]
    again = court.Homography.fit(pts)
    probe = np.array([[2.0, 18.0], [8.0, 1.0]])
    assert np.allclose(again.to_pixels(probe), full.to_pixels(probe), atol=0.5)


def test_fit_rejects_unknown_point():
    with pytest.raises(ValueError, match="unknown"):
        court.Homography.fit({**BROADCAST, "net_post": (1.0, 1.0)})


def test_court_polygon_with_margin_grows_outwards():
    hom = court.Homography.fit(BROADCAST)
    tight = hom.court_polygon_px()
    wide = hom.court_polygon_px(margin_m=1.0)
    assert wide[:, 0].min() < tight[:, 0].min()
    assert wide[:, 1].max() > tight[:, 1].max()


def test_minimap_has_court_lines():
    img, to_px = court.minimap(scale=10)
    assert img.shape == (20 * 10 + 40, 10 * 10 + 40, 3)
    x, y = to_px((5.0, 10.0))  # net centre
    assert img[y, x].tolist() == [255, 255, 255]


def test_config_roundtrip(tmp_path):
    cfg = config.CourtConfig(
        source="match_a.mp4", frame_size=(1920, 1080), points=BROADCAST, still_at_s=600
    )
    path = tmp_path / "court.json"
    config.save(cfg, path)
    loaded = config.load(path)
    assert loaded == cfg
    assert json.loads(path.read_text())["points"]["far_left"] == [582.8, 317.9]


def test_config_applies_lens_before_fitting(tmp_path):
    full = court.Homography.fit(BROADCAST)
    ln = lens.Lens(-1.0, 0.0, 960, 540, 1920)
    raw = {k: tuple(ln.distort(np.array([v]))[0]) for k, v in BROADCAST.items()}
    cfg = config.CourtConfig(
        source="x",
        frame_size=(1920, 1080),
        points=raw,
        lens=config.LensModel(k1=-1.0, k2=0.0),
    )
    probe = np.array([[2.0, 18.0], [8.0, 1.0]])
    assert np.allclose(
        cfg.homography().to_pixels(probe), full.to_pixels(probe), atol=0.5
    )
    path = tmp_path / "c.json"
    config.save(cfg, path)
    saved = json.loads(path.read_text())["lens"]
    assert (saved["k1"], saved["k2"]) == (-1.0, 0.0)


def test_config_rejects_point_outside_frame():
    with pytest.raises(ValueError, match="outside"):
        config.CourtConfig(source="x", frame_size=(1280, 720), points=BROADCAST)
