"""Motion signal processing on the two hand-height signals (pure functions, no devices).

Same functions are used live (app) and offline (recordings / report)."""
from collections import deque

import numpy as np
from scipy import signal

import config as C
from events import MotionFeatures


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


def wrist_peaks(t, y_f, f0):
    """Times of the wrist tops (local maxima) of a filtered height signal.

    Peaks closer than 0.6 of a period are merged, and small bumps (< 30 % of the
    peak-to-peak range) are ignored, so each stroke gives one peak. A parabola through
    the three samples around each maximum gives sub-sample timing."""
    if len(y_f) < 5:
        return np.zeros(0)
    fs = 1.0 / np.median(np.diff(t))
    dist = max(1, int(0.6 * fs / f0)) if np.isfinite(f0) and f0 > 0 else int(fs / C.F0_RANGE_HZ[1])
    prom = 0.3 * (np.max(y_f) - np.min(y_f))
    pk, _ = signal.find_peaks(y_f, distance=dist, prominence=prom)
    out = []
    for k in pk:
        if 0 < k < len(y_f) - 1:
            a, b, c = y_f[k - 1:k + 2]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
            out.append(t[k] + d / fs)
    return np.array(out)


def analyse_window(t, yL, yR, scale, t0, t1, sos=None):
    """All gesture features of the samples with t0 <= t <= t1 -> MotionFeatures.

    t, yL, yR: frame times and wrist heights (NaN = not found); scale: shoulder width
    (same units as y) used to make the amplitude distance-independent."""
    sos = bandpass_sos() if sos is None else sos
    mf = MotionFeatures(t_center=0.5 * (t0 + t1), t0=t0, t1=t1)
    m = (t >= t0) & (t <= t1)
    # enough frames for the window? Rate-independent: the frames must cover the window
    # (first one within a quarter window of t0) at >= MIN_FPS. The analysis resamples
    # to MOTION_FS anyway, so 10-20 fps laptops work too.
    n = int(m.sum())
    if n < max(6, C.MIN_FPS * (t1 - t0)) or t[m][0] > t0 + 0.25 * (t1 - t0):
        mf.reason = "no data"
        return mf
    okL, okR = ~np.isnan(yL[m]), ~np.isnan(yR[m])
    mf.both_frac = float(np.mean(okL & okR))
    if okL.sum() < 4 or okR.sum() < 4:
        mf.reason = "hands not found"
        return mf
    sc = scale if np.isfinite(scale) and scale > 0 else 1.0
    tu, a = resample_uniform(t[m], yL[m] / sc, t0=t0, t1=t1)
    _, b = resample_uniform(t[m], yR[m] / sc, t0=t0, t1=t1)
    n = min(len(a), len(b))
    tu, a, b = tu[:n], a[:n], b[:n]
    af, bf = bandpass_zero_phase(a, sos), bandpass_zero_phase(b, sos)
    mf.corr = corr_coef(af, bf)
    # anti-phase motion lives in the difference signal, in-phase motion in the sum
    mf.f0, mf.sharp = dominant_freq(af - bf if mf.corr < 0 else af + bf)
    mf.ampL, mf.ampR = float(np.std(af)), float(np.std(bf))
    mf.peaksL, mf.peaksR = wrist_peaks(tu, af, mf.f0), wrist_peaks(tu, bf, mf.f0)

    # gesture checks, in order of importance (first failure is shown in the UI)
    if mf.both_frac < 0.7:
        mf.reason = "both hands not visible"
    elif mf.amp < C.AMP_MIN:
        mf.reason = "move more"
    elif mf.corr > C.CORR_PASS:
        mf.reason = "hands together" if mf.corr > 0.3 else "not alternating"
    elif not (C.F0_RANGE_HZ[0] <= mf.f0 <= C.F0_RANGE_HZ[1]):
        mf.reason = "too slow" if (np.isfinite(mf.f0) and mf.f0 < C.F0_RANGE_HZ[0]) else "too fast"
    else:
        mf.ok = True
    return mf


def wave_cycles(t, yL, yR, scale, t0, t1, sos=None, context_s=1.5):
    """Number of hand periods between t0 and t1 (fractional, e.g. 1.7).

    The 67 motion is the difference signal d = yL - yR (anti-phase hands add up in d).
    After the zero-phase band-pass, the analytic signal d + j*H{d} (Hilbert transform)
    gives the instantaneous phase; one full hand period = 2*pi of phase, so
        cycles = (phase(t1) - phase(t0)) / (2*pi).
    The analysis runs on [t0 - context_s, t1 + context_s] (where available) so the
    filter and Hilbert edge effects stay outside the counted interval."""
    sos = bandpass_sos() if sos is None else sos
    m = (t >= t0 - context_s) & (t <= t1 + context_s)
    if m.sum() < 10:
        return np.nan
    sc = scale if np.isfinite(scale) and scale > 0 else 1.0
    ta, tb = t[m][0], t[m][-1]
    tu, a = resample_uniform(t[m], yL[m] / sc, t0=ta, t1=tb)
    _, b = resample_uniform(t[m], yR[m] / sc, t0=ta, t1=tb)
    n = min(len(a), len(b))
    if n < 10 or tu[0] > t0 or tu[n - 1] < t1:      # counted interval not fully covered
        return np.nan
    d = bandpass_zero_phase(a[:n], sos) - bandpass_zero_phase(b[:n], sos)
    ph = np.unwrap(np.angle(signal.hilbert(d)))      # instantaneous phase (rad)
    c = (np.interp(t1, tu[:n], ph) - np.interp(t0, tu[:n], ph)) / (2 * np.pi)
    return float(abs(c))                             # sign only depends on which hand leads


class MotionBuffer:
    """Live history of tracker observations + windowed analysis.

    add() every frame; latest() returns the analysis of the last MOTION_WIN_S seconds
    (recomputed at most every MOTION_HOP_S); analyse(t0, t1) analyses any past window
    (used by fusion to look at the motion around an utterance)."""

    def __init__(self, history_s=C.MOTION_HISTORY_S):
        self.obs = deque()                     # TrackObs, oldest first
        self.history_s = history_s
        self.sos = bandpass_sos()
        self._last = None                      # last MotionFeatures
        self.features = deque(maxlen=int(history_s / C.MOTION_HOP_S) + 1)  # for plots

    def add(self, obs):
        self.obs.append(obs)
        while self.obs and obs.t - self.obs[0].t > self.history_s:
            self.obs.popleft()

    @property
    def t_latest(self):
        return self.obs[-1].t if self.obs else -np.inf

    def arrays(self):
        """(t, yL, yR, scale) of the whole history as numpy arrays."""
        if not self.obs:
            z = np.zeros(0)
            return z, z, z, np.nan
        t = np.fromiter((o.t for o in self.obs), float, len(self.obs))
        yL = np.fromiter((o.yL for o in self.obs), float, len(self.obs))
        yR = np.fromiter((o.yR for o in self.obs), float, len(self.obs))
        sc = np.fromiter((o.scale for o in self.obs), float, len(self.obs))
        scale = float(np.nanmedian(sc)) if np.any(np.isfinite(sc)) else np.nan
        return t, yL, yR, scale

    def analyse(self, t0, t1):
        t, yL, yR, scale = self.arrays()
        return analyse_window(t, yL, yR, scale, t0, t1, self.sos)

    def cycles(self, t0, t1):
        """Hand periods between t0 and t1 (see wave_cycles)."""
        t, yL, yR, scale = self.arrays()
        return wave_cycles(t, yL, yR, scale, t0, t1, self.sos)

    def live(self):
        """Fast readout for the UI: LIVE_WIN_S window every frame, speed from the
        Hilbert phase over LIVE_FREQ_S, and a status that only switches after it held
        for LIVE_HOLD_S (no flicker at transitions)."""
        t1 = self.t_latest
        mf = self.analyse(t1 - C.LIVE_WIN_S, t1)
        te = t1 - C.LIVE_FREQ_LAG_S
        w = self.cycles(te - C.LIVE_FREQ_S, te)
        if np.isfinite(w) and mf.reason not in ("no data", "hands not found"):
            mf.f0 = w / C.LIVE_FREQ_S                      # periods per second = Hz
        state = (mf.ok, mf.reason)
        if not hasattr(self, "_shown"):
            self._shown, self._cand, self._cand_t = state, state, t1
        if state != self._cand:                            # new candidate state
            self._cand, self._cand_t = state, t1
        elif state != self._shown and t1 - self._cand_t >= C.LIVE_HOLD_S:
            self._shown = state                            # held long enough -> show it
        mf.ok, mf.reason = self._shown
        return mf

    def latest(self):
        """Analysis of the last window; recomputed once per hop."""
        t1 = self.t_latest
        if self._last is None or t1 - self._last.t1 >= C.MOTION_HOP_S:
            self._last = self.analyse(t1 - C.MOTION_WIN_S, t1)
            self.features.append(self._last)
        return self._last

    def filtered_tail(self, seconds):
        """Band-passed wrist heights of the last `seconds` (for the live plot)."""
        t, yL, yR, scale = self.arrays()
        if len(t) < 10:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        t1 = t[-1]
        m = t >= t1 - seconds
        sc = scale if np.isfinite(scale) and scale > 0 else 1.0
        tu, a = resample_uniform(t[m], yL[m] / sc, t0=t[m][0], t1=t1)
        _, b = resample_uniform(t[m], yR[m] / sc, t0=t[m][0], t1=t1)
        n = min(len(a), len(b))
        if n < 10:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        return tu[:n], bandpass_zero_phase(a[:n], self.sos), bandpass_zero_phase(b[:n], self.sos)
