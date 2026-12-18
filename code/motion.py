"""Motion signal processing on the two hand-height signals (pure functions, no devices).

Same functions are used live (app) and offline (recordings / report)."""
import numpy as np
from scipy import signal

import config as C


def resample_uniform(t, y, fs=C.MOTION_FS, t0=None, t1=None):
    """Resample irregular samples (t, y) to a uniform grid at fs.

    The webcam frame rate is not constant (drops in dim light), and filters/FFT
    assume uniform sampling, so we interpolate on the timestamps first.
    NaNs (hand lost) are filled by linear interpolation from valid neighbours.
    Returns (tu, yu)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return np.array([]), np.array([])
    t0 = t[0] if t0 is None else t0
    t1 = t[-1] if t1 is None else t1
    tu = np.arange(t0, t1, 1.0 / fs)
    yu = np.interp(tu, t[ok], y[ok])  # holds the end values outside the valid range
    return tu, yu


def bandpass_sos(fs=C.MOTION_FS, lo=C.BP_LOW_HZ, hi=C.BP_HIGH_HZ, order=C.BP_ORDER):
    """Butterworth band-pass in second-order sections (numerically safe)."""
    return signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def bandpass_zero_phase(y, sos=None):
    """Zero-phase band-pass (forward + backward), so peaks keep their true time.

    TA feedback: a causal filter delays the 1-5 Hz motion by a large fraction of a
    period, which would skew the audio-visual sync score. On a short window we use
    sosfiltfilt with a reduced pad length so it also works on 2 s (60 samples)."""
    sos = bandpass_sos() if sos is None else sos
    y = np.asarray(y, float) - np.mean(y)             # remove DC first
    padlen = min(3 * (2 * sos.shape[0] + 1), len(y) - 1)
    return signal.sosfiltfilt(sos, y, padlen=padlen)


def corr_coef(a, b):
    """Normalised correlation at lag 0: -1 = anti-phase (a 67), +1 = in phase."""
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 0 else 0.0


def dominant_freq(y, fs=C.MOTION_FS, nfft=C.NFFT_MOTION, band=C.F0_RANGE_HZ):
    """Waving frequency from a Hann-windowed, zero-padded FFT + parabolic peak
    interpolation (TA feedback: 2 s gives only 0.5 Hz raw bins).
    Returns (f0_Hz, peak_to_mean_ratio)."""
    yw = (y - np.mean(y)) * np.hanning(len(y))
    spec = np.abs(np.fft.rfft(yw, n=nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    idx = np.where((f >= band[0]) & (f <= band[1]))[0]
    if len(idx) < 3 or spec[idx].max() <= 0:
        return np.nan, 0.0
    k = idx[np.argmax(spec[idx])]
    # parabolic interpolation on log power around the peak bin
    if 0 < k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-20)
        delta = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    else:
        delta = 0.0
    f0 = f[k] + delta * fs / nfft
    sharp = float(spec[k] / (spec[idx].mean() + 1e-20))  # rhythm regularity
    return float(f0), sharp


def sliding_corr(tu, yL_f, yR_f, win_s=C.MOTION_WIN_S, hop_s=C.MOTION_HOP_S, fs=C.MOTION_FS):
    """corr(yL, yR) on sliding windows of already filtered signals.
    Returns (window centre times, corr values)."""
    n = int(round(win_s * fs))
    h = int(round(hop_s * fs))
    tc, cc = [], []
    for s in range(0, len(tu) - n + 1, h):
        tc.append(tu[s + n // 2])
        cc.append(corr_coef(yL_f[s:s + n], yR_f[s:s + n]))
    return np.array(tc), np.array(cc)
