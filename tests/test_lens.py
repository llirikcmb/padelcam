import numpy as np

from padelcam.geometry import lens


def _bend(lens_, pts):
    """Raw pixels of undistorted points, i.e. what the camera would record."""
    return lens_.distort(pts)


def test_identity_lens_is_passthrough():
    ln = lens.Lens.none((1920, 1080))
    pts = np.array([[0.0, 0.0], [1919.0, 1079.0], [960.0, 540.0]])
    assert np.allclose(ln.undistort(pts), pts)
    assert np.allclose(ln.distort(pts), pts)


def test_distort_inverts_undistort():
    ln = lens.Lens(-1.3, -0.3, 960, 540, 1920)
    raw = np.array([[80.0, 808.0], [1815.0, 748.0], [952.0, 869.0], [10.0, 10.0]])
    assert np.allclose(ln.distort(ln.undistort(raw)), raw, atol=0.05)


def test_fit_recovers_distortion_from_bent_lines():
    truth = lens.Lens(-1.2, 0.2, 960, 540, 1920)
    rng = np.random.default_rng(1)
    straight = []
    for (x0, y0), (x1, y1) in [
        ((100, 850), (1850, 800)),
        ((940, 500), (960, 1000)),
        ((300, 450), (150, 900)),
        ((1600, 450), (1800, 900)),
    ]:
        t = np.linspace(0, 1, 60)[:, None]
        pts = np.array([x0, y0]) + (np.array([x1 - x0, y1 - y0])) * t
        straight.append(_bend(truth, pts) + rng.normal(0, 0.3, pts.shape))
    fitted, rms = lens.Lens.fit(straight, (1920, 1080))
    assert rms < 1.0
    # The two coefficients trade off against each other a little; what has
    # to agree is where points land.
    probe = np.array([[80.0, 808.0], [1815.0, 748.0], [700.0, 420.0]])
    assert np.abs(fitted.undistort(probe) - truth.undistort(probe)).max() < 3.0


def test_fit_line_and_intersect_ignore_outliers():
    a = np.array([[x, 2 * x + 1.0] for x in range(50)] + [[10.0, 500.0]])
    b = np.array([[x, 100.0 - x] for x in range(50)])
    la = lens.fit_line(a)
    lb = lens.fit_line(b)
    assert la[2].sum() == 50  # the outlier was dropped
    p = lens.intersect(la, lb)
    assert np.allclose(p, [33.0, 67.0], atol=1e-6)
