"""The sound of a hit: a short broadband click.

A racket meeting the ball makes a sharp click well above the hum of a
hall; the onset strength is the rise of the log spectrum between 1 and
8 kHz from one 5 ms step to the next (spectral flux), scaled by its own
median and spread so that a quiet and a loud recording look alike.

The sound is late against the picture by a constant that depends on the
recording (0.16 to 0.2 s on our footage): it is found without labels, as
the lag at which the clicks line up best with the ball's path breaks
(the middle of the best lags: a window of +-CLICK_S lines a click up
over a plateau).
Clicks from neighbouring courts are heard too, so the sound only adds
evidence to what the picture says; a recording without sound is
processed from the picture alone.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 22050
HOP = 110  # samples: 5 ms
NPERSEG = 512
CHUNK_FRAMES = 12000  # a minute of spectrogram at a time
BAND_HZ = (1000.0, 8000.0)
LAGS_S = (-0.2, 0.5)  # where the sound's delay is looked for
LAG_STEP_S = 0.01
CLICK_S = 0.04  # a click within this of the (shifted) event
TOP = 0.99  # the delay: middle of the lags that line clicks up this well
NEAR_S = 0.15  # a wider look
BACKGROUND_S = 1.0  # for the level around
BUSY_S = 0.5  # other clicks within this ...
BUSY_LEVEL = 5.0  # ... above this

FEATURES = [
    "click",  # loudest onset within CLICK_S (log)
    "click_near",  # within NEAR_S (log)
    "click_lag",  # |time| of that loudest onset from the event, s
    "click_sharp",  # within 20 ms (log)
    "background",  # typical onset level within BACKGROUND_S (log)
    "click_over",  # click_sharp - background
    "busy",  # onset steps over BUSY_LEVEL within BUSY_S
]


@dataclass
class Onsets:
    """Onset strength through a stretch of sound, every HOP samples."""

    t: np.ndarray  # seconds of the recording
    strength: np.ndarray  # scaled spectral flux


def load(
    path: Path | str, start_s: float, duration_s: float | None
) -> np.ndarray | None:
    """Mono samples at RATE from `path` (a video or a sound file), or None
    if it has no sound."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed to read sound")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s:.3f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True, check=False)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def onsets(x: np.ndarray, rate: int = RATE, start_s: float = 0.0) -> Onsets:
    """Onset strength every HOP samples; times are start_s + seconds.

    The spectrogram is that of scipy.signal.stft (zero boundary, padded),
    worked out CHUNK_FRAMES frames at a time: a whole match at once would
    take several GB."""
    from scipy.signal import stft

    half = NPERSEG // 2
    xp = np.concatenate([np.zeros(half, x.dtype), x, np.zeros(half, x.dtype)])
    xp = np.concatenate([xp, np.zeros((-(len(xp) - NPERSEG)) % HOP, x.dtype)])
    n = (len(xp) - NPERSEG) // HOP + 1
    flux = np.empty(n - 1)
    prev = None
    for a in range(0, n, CHUNK_FRAMES):
        b = min(a + CHUNK_FRAMES, n)
        f, _, z = stft(
            xp[a * HOP : (b - 1) * HOP + NPERSEG],
            rate,
            nperseg=NPERSEG,
            noverlap=NPERSEG - HOP,
            boundary=None,
            padded=False,
        )
        band = (f > BAND_HZ[0]) & (f < BAND_HZ[1])
        s = np.log1p(np.abs(z[band]) * 100)
        if prev is not None:
            s = np.concatenate([prev, s], axis=1)
        d = np.maximum(0.0, np.diff(s, axis=1)).sum(axis=0)
        flux[a - (prev is not None) : b - 1] = d
        prev = s[:, -1:]
    t = np.arange(1, n) * HOP / rate
    q1, med, q3 = np.percentile(flux, [25, 50, 75])
    return Onsets(t + start_s, (flux - med) / (q3 - q1 + 1e-9))


def _peaks(o: Onsets, times: np.ndarray, half_s: float) -> np.ndarray:
    """The strongest onset within half_s of each of `times`."""
    dt = o.t[1] - o.t[0]
    half = max(0, round(half_s / dt))
    idx = np.clip(np.searchsorted(o.t, times), half, len(o.t) - half - 1)
    win = np.lib.stride_tricks.sliding_window_view(o.strength, 2 * half + 1)
    return win[np.clip(idx - half, 0, len(win) - 1)].max(axis=1)


def delay(o: Onsets, event_times: np.ndarray) -> float:
    """The lag (s) at which onsets line up best with the events."""
    lags = np.arange(LAGS_S[0], LAGS_S[1] + 1e-9, LAG_STEP_S)
    gain = np.array([_peaks(o, event_times + lag, CLICK_S).mean() for lag in lags])
    best = int(np.argmax(gain))
    a = b = best  # a click lines up over a plateau CLICK_S wide each way
    while a > 0 and gain[a - 1] >= TOP * gain[best]:
        a -= 1
    while b < len(gain) - 1 and gain[b + 1] >= TOP * gain[best]:
        b += 1
    return float(np.round((lags[a] + lags[b]) / 2, 3))


def features(o: Onsets, times: np.ndarray, lag: float) -> np.ndarray:
    """FEATURES for events at `times` (seconds of the recording)."""
    at = np.asarray(times, float) + lag
    dt = o.t[1] - o.t[0]
    pos = lambda v: np.log1p(np.maximum(v, 0.0))
    click = pos(_peaks(o, at, CLICK_S))
    near = pos(_peaks(o, at, NEAR_S))
    sharp = pos(_peaks(o, at, 0.02))
    half, back, busy = round(NEAR_S / dt), round(BACKGROUND_S / dt), round(BUSY_S / dt)
    n = len(o.t)
    lag_out, bg, cnt = [], [], []
    for i in np.searchsorted(o.t, at):
        w = o.strength[max(0, i - half) : min(n, i + half + 1)]
        lag_out.append(abs(int(np.argmax(w)) - min(i, half)) * dt if len(w) else NEAR_S)
        b = o.strength[max(0, i - back) : min(n, i + back)]
        bg.append(np.median(np.abs(b)) if len(b) else 0.0)
        c = o.strength[max(0, i - busy) : min(n, i + busy)]
        cnt.append(float((c > BUSY_LEVEL).sum()))
    bgl = np.log1p(np.asarray(bg))
    return np.c_[click, near, lag_out, sharp, bgl, sharp - bgl, cnt]


def tag(cands, source: Path | str, start_s: float, end_s: float) -> float | None:
    """Add the sound FEATURES to each candidate (anything with .t and
    .features) from `source` between start_s and end_s. The delay of the
    sound behind the picture, or None if `source` has no sound."""
    sound = load(source, start_s, end_s - start_s + 1.0)
    if sound is None:
        return None
    o = onsets(sound, start_s=start_s)
    ts = np.array([c.t for c in cands])
    lag = delay(o, ts)
    for c, row in zip(cands, features(o, ts, lag), strict=True):
        c.features.update(zip(FEATURES, map(float, row), strict=True))
    return lag
