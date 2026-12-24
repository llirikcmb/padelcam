import numpy as np

from padelcam.people import inplay, pose


def test_window_means_over_finite_samples():
    a = np.array([1.0, np.nan, 3.0, 5.0])
    w = inplay.window(a, -1, 0)
    np.testing.assert_allclose(w, [1.0, 1.0, 3.0, 4.0])
    assert np.isnan(inplay.window(a, 1, 1)[3])  # nothing after the end


def test_segments_bridge_short_dips_and_drop_short_stretches():
    t = np.arange(0, 20, 0.25)
    lo = np.full(len(t), -5.0)
    lo[(t >= 2) & (t < 5)] = 2  # a stretch with a dip at 5.0-5.25
    lo[(t >= 5.25) & (t < 8)] = 2
    lo[(t >= 12) & (t < 12.5)] = 2  # too short
    assert inplay.segments(t, lo) == [(2.0, 8.0)]


def test_features_have_names_and_rows_per_sample():
    n = 40
    K = np.random.default_rng(0).uniform(0, 100, (n, 4, 17, 3)).astype(np.float32)
    B = np.tile(np.array([0, 0, 50, 100], np.float32), (n, 4, 1))
    XY = np.tile(np.array([5.0, 3.0], np.float32), (n, 4, 1))
    p = pose.Poses(np.arange(n) * 0.25, np.arange(n), K, B, XY, 0.25)
    X, names = inplay.features(p)
    assert X.shape == (n, len(names)) and len(set(names)) == len(names)
