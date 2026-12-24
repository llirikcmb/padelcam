import numpy as np

from padelcam.media import audio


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


def test_onsets_a_minute_at_a_time_match_one_spectrogram(monkeypatch):
    from scipy.signal import stft

    x = np.random.default_rng(0).normal(0, 0.1, 30_011).astype(np.float32)
    f, t, z = stft(
        x, audio.RATE, nperseg=audio.NPERSEG, noverlap=audio.NPERSEG - audio.HOP
    )
    band = (f > audio.BAND_HZ[0]) & (f < audio.BAND_HZ[1])
    s = np.log1p(np.abs(z[band]) * 100)
    flux = np.maximum(0.0, np.diff(s, axis=1)).sum(axis=0)
    monkeypatch.setattr(audio, "CHUNK_FRAMES", 37)  # many chunks
    o = audio.onsets(x)
    q1, med, q3 = np.percentile(flux, [25, 50, 75])
    assert np.allclose(o.t, t[1:])
    assert np.allclose(o.strength, (flux - med) / (q3 - q1 + 1e-9), atol=1e-4)
