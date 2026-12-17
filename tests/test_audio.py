import numpy as np

from padelcam import audio


def clicks(times, length_s, rate=audio.RATE, seed=0):
    rng = np.random.default_rng(seed)
    x = 0.01 * rng.standard_normal(int(length_s * rate)).astype(np.float32)
    for t in times:
        i = int(t * rate)
        x[i : i + 60] += rng.standard_normal(60).astype(np.float32) * 0.8
    return x


def test_clicks_stand_out_and_the_delay_is_found():
    events = np.arange(1.0, 29.0, 1.3)
    o = audio.onsets(clicks(events + 0.18, 30.0), start_s=100.0)
    lag = audio.delay(o, events + 100.0)
    assert abs(lag - 0.18) <= 0.02
    f = audio.features(o, events + 100.0, lag)
    quiet = audio.features(o, events + 100.65, lag)
    assert f.shape == (len(events), len(audio.FEATURES))
    col = audio.FEATURES.index("click")
    assert f[:, col].min() > quiet[:, col].max()
