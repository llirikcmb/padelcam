import numpy as np

from padelcam.geometry import lens


def test_identity_lens_is_passthrough():
    ln = lens.Lens.none((1920, 1080))
    pts = np.array([[0.0, 0.0], [1919.0, 1079.0], [960.0, 540.0]])
    assert np.allclose(ln.undistort(pts), pts)
    assert np.allclose(ln.distort(pts), pts)


def test_distort_inverts_undistort():
    ln = lens.Lens(-1.3, -0.3, 960, 540, 1920)
    raw = np.array([[80.0, 808.0], [1815.0, 748.0], [952.0, 869.0], [10.0, 10.0]])
    assert np.allclose(ln.distort(ln.undistort(raw)), raw, atol=0.05)
