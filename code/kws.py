"""Keyword spotting: a small classifier that tells "six", "seven", other words and
noise apart in 0.8 s of audio, trained on Google Speech Commands v0.02 with added
noise (tools/train_kws.py). A "six seven" is a window where "six" wins followed,
0.15-1.2 s later, by a window where "seven" wins.

Features: the Lab 9 MFCC (25 ms / 10 ms, 26 Mel, 13 coeffs) of 0.8 s = 78 frames,
flattened to 1014 numbers, standardised, then a 2-layer MLP (scikit-learn).
Live and offline use the same KWSRecognizer.recognize() as the DTW recogniser."""
import os

import numpy as np

import config as C
from mfcc import mfcc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = int(round(C.KWS_WIN_S * C.AUDIO_FS))                       # 12800 samples
N_FR = 1 + (WIN - int(round(C.FRAME_LEN_S * C.AUDIO_FS))) // int(round(C.FRAME_HOP_S * C.AUDIO_FS))  # 78


def fit_length(x, n=WIN, rng=None):
    """Crop or zero-pad a clip to exactly n samples. A long clip keeps the part around
    its energy centre; a short one is placed at a random (or centred) position."""
    x = np.asarray(x, float)
    if len(x) >= n:
        e = x ** 2
        c = int(np.sum(np.arange(len(x)) * e) / (e.sum() + 1e-12))     # energy centre
        s = int(np.clip(c - n // 2, 0, len(x) - n))
        return x[s:s + n]
    out = np.zeros(n)
    s = (n - len(x)) // 2 if rng is None else int(rng.integers(0, n - len(x) + 1))
    out[s:s + len(x)] = x
    return out


def clip_features(x):
    """Feature vector of one clip cut to KWS_WIN_S: flattened MFCC (78 x 13)."""
    return mfcc(fit_length(x)).reshape(-1)


def trim_active(x, fs=C.AUDIO_FS, rel_db=30.0):
    """The part of a clip that is within rel_db of its loudest 10 ms frame (the word)."""
    hop = int(C.FRAME_HOP_S * fs)
    n = len(x) // hop
    if n < 2:
        return x
    e = 10 * np.log10(np.mean(x[:n * hop].reshape(n, hop) ** 2, 1) + 1e-12)
    on = np.where(e > e.max() - rel_db)[0]
    return x[on[0] * hop:(on[-1] + 1) * hop]


def load_model(path=None):
    import joblib
    path = path or os.path.join(ROOT, C.KWS_MODEL)
    return joblib.load(path) if os.path.exists(path) else None


def frame_onset(x, fs, t_x0, t_from, t_to):
    """Start of the word between t_from and t_to: the first 10 ms frame that is loud
    (> floor + 10 dB) or hissy (high ZCR and > floor + 3 dB). Both "six" and "seven"
    begin with /s/, which is quiet but has many zero crossings."""
    hop = int(C.FRAME_HOP_S * fs)
    a = max(int((t_from - t_x0) * fs) // hop, 0)
    b = min(int((t_to - t_x0) * fs) // hop, len(x) // hop)
    if b <= a:
        return np.nan
    fr = x[:(len(x) // hop) * hop].reshape(-1, hop)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    sgn = np.signbit(fr)
    z = np.mean(sgn[:, 1:] != sgn[:, :-1], 1)
    floor = np.percentile(e, 10)
    on = (e > floor + C.VAD_ON_DB) | ((z > C.VAD_ZCR_MIN) & (e > floor + C.VAD_ZCR_DB))
    idx = np.where(on[a:b])[0]
    return t_x0 + (a + idx[0]) * hop / fs if len(idx) else np.nan


def frame_feats(x, fs=C.AUDIO_FS):
    """Per 10 ms frame: energy (dB), ZCR, and the noise floor of the clip."""
    hop = int(C.FRAME_HOP_S * fs)
    fr = x[:(len(x) // hop) * hop].reshape(-1, hop)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    sgn = np.signbit(fr)
    z = np.mean(sgn[:, 1:] != sgn[:, :-1], 1)
    return dict(e=e, z=z, floor=float(np.percentile(e, 10)) if len(e) else -120.0, hop=hop / fs)


def word_onset(fe, t_x0, t_from, t_to):
    """Onset of "six" / "seven" between t_from and t_to.

    Both words are /s/ + vowel. We look for the vowel (loud, few zero crossings) that
    comes right after a hiss (/s/: many zero crossings), and take the start of that
    hiss, but at most KWS_S_MAX_S before the vowel. The limit matters for "seven":
    "six" ends in /ks/, which runs straight into the /s/ of "seven" without a gap,
    so the first hissy frame after "six" (the old rule) is the /ks/, too early.
    Falls back to frame_onset's rule (first loud or hissy frame) if no vowel is found."""
    e, z, fl, hop = fe["e"], fe["z"], fe["floor"], fe["hop"]
    a = max(int((t_from - t_x0) / hop), 0)
    b = min(int((t_to - t_x0) / hop), len(e))
    if b - a < 3:
        return np.nan
    hiss = (z > C.VAD_ZCR_MIN) & (e > fl + C.VAD_ZCR_DB)
    vowel = (z < C.KWS_VOWEL_ZCR) & (e > fl + C.VAD_ON_DB + 5)
    smax = int(round(C.KWS_S_MAX_S / hop))
    for k in range(a + 2, b):
        # first vowel frame with at least 2 hiss frames in the 60 ms before it
        if vowel[k] and not vowel[k - 1] and hiss[max(k - 6, 0):k].sum() >= 2:
            j = max(i for i in range(max(k - 6, 0), k) if hiss[i])   # last hiss frame
            while j > max(a, k - 25) and (hiss[j - 1] or hiss[j - 2]):  # walk back over the hiss
                j -= 1
            return t_x0 + max(j, k - smax) * hop
    on = (e > fl + C.VAD_ON_DB) | hiss
    idx = np.where(on[a:b])[0]
    return t_x0 + (a + idx[0]) * hop if len(idx) else np.nan


class KWSRecognizer:
    """Same use as speech.Recognizer: recognize(x, t0, fs, seg) -> SpeechEvent, plus
    recognize_all() -> one SpeechEvent per "six seven" in the segment (used live).
    x may include some context around the VAD segment seg = (t_start, t_end)."""

    def __init__(self, model=None, word_th=C.KWS_WORD_TH):
        self.m = model or load_model()
        if self.m is not None and self.m.get("win_s", C.KWS_WIN_S) != C.KWS_WIN_S:
            raise ValueError("models/kws.joblib was trained with another KWS_WIN_S -> retrain")
        if self.m is None:
            raise FileNotFoundError(f"{C.KWS_MODEL} not found -> run tools/train_kws.py")
        self.classes = list(self.m["classes"])
        self.word_th = word_th
        self.threshold = word_th        # shown by the tools
        self.templates = []             # (no templates; keeps the tools' printout simple)
        self.n_pos = 1

    def posteriors(self, x, t0, fs=C.AUDIO_FS):
        """Class probabilities of KWS_WIN_S windows every KWS_HOP_S over x.
        Returns (window centre times, probs (n_windows, n_classes))."""
        x = np.asarray(x, float)
        if len(x) < WIN:                                   # short: pad both sides
            pad = WIN - len(x)
            x = np.concatenate([np.zeros(pad // 2), x, np.zeros(pad - pad // 2)])
            t0 -= (pad // 2) / fs
        F = mfcc(x, fs)                                     # MFCC once for all windows
        step = int(round(C.KWS_HOP_S / C.FRAME_HOP_S))
        starts = list(range(0, len(F) - N_FR + 1, step))
        if starts[-1] != len(F) - N_FR:
            starts.append(len(F) - N_FR)
        X = np.stack([F[s:s + N_FR].reshape(-1) for s in starts])
        P = self.m["model"].predict_proba(self.m["scaler"].transform(X))
        tc = t0 + (np.array(starts) * C.FRAME_HOP_S + C.KWS_WIN_S / 2)
        return tc, P

    def recognize_all(self, x, t0, fs=C.AUDIO_FS, seg=None):
        """All "six seven"s in one VAD segment, one SpeechEvent each (people shout
        "six seven six seven ..." without pausing, so one segment can hold 1-2 phrases).
        Every "six" peak above KWS_WORD_TH is paired with the strongest "seven" peak
        0.15-1.2 s after it and before the next "six". No pair -> one non-hit event."""
        from speech import SpeechEvent, pitch_range_st
        from scipy.signal import find_peaks
        x = np.asarray(x, float)
        seg = seg or (t0, t0 + len(x) / fs)
        tc, P = self.posteriors(x, t0, fs)
        keep = (tc >= seg[0] - 0.25) & (tc <= seg[1] + 0.25)
        tc, P = tc[keep], P[keep]
        p6 = P[:, self.classes.index("six")]
        p7 = P[:, self.classes.index("seven")]
        fe = frame_feats(x, fs)
        dist_w = max(1, int(round(C.KWS_PEAK_SEP_S / C.KWS_HOP_S)))

        def peaks(p):        # local maxima above the word threshold (edges included)
            k, _ = find_peaks(np.r_[0.0, p, 0.0], height=self.word_th, distance=dist_w)
            return k - 1

        pk6, pk7 = peaks(p6), peaks(p7)
        pairs, used = [], set()
        for n, i in enumerate(pk6):
            nxt = tc[pk6[n + 1]] if n + 1 < len(pk6) else np.inf
            cand = [j for j in pk7 if j not in used
                    and C.KWS_GAP_S[0] <= tc[j] - tc[i] <= C.KWS_GAP_S[1] and tc[j] < nxt]
            if cand:
                j = max(cand, key=lambda j: p7[j])
                used.add(j)
                pairs.append((i, j))
        hits = bool(pairs)
        if not pairs:        # best pair below the threshold -> report it as a miss
            best, bp = 0.0, None
            for i in range(len(tc)):
                ok = (tc - tc[i] >= C.KWS_GAP_S[0]) & (tc - tc[i] <= C.KWS_GAP_S[1])
                if ok.any():
                    j = np.where(ok)[0][np.argmax(p7[ok])]
                    if min(p6[i], p7[j]) > best:
                        best, bp = min(p6[i], p7[j]), (i, j)
            pairs = [bp] if bp is not None else [None]

        evs, prev_end = [], seg[0]
        for n, pr in enumerate(pairs):
            if pr is None:
                e0, e1, t6, t7, sc = seg[0], seg[1], np.nan, np.nan, 0.0
            else:
                i, j = pr
                c6, c7 = tc[i], tc[j]
                t6 = word_onset(fe, t0, max(c6 - 0.55, prev_end - 0.05, seg[0] - 0.05), c6 + 0.15)
                t6 = max(c6 - 0.25, seg[0]) if np.isnan(t6) else t6
                t7 = word_onset(fe, t0, max(c7 - 0.5, t6 + 0.15), c7 + 0.15)
                t7 = max(c7 - 0.25, t6 + 0.15) if np.isnan(t7) else t7
                sc = float(min(p6[i], p7[j]))
                # this phrase = from "six" to the end of "seven" (next phrase or segment end)
                nxt6 = tc[pairs[n + 1][0]] - 0.4 if hits and n + 1 < len(pairs) else np.inf
                e0 = max(seg[0] - 0.2, min(t6 - 0.05, c6))
                e1 = min(seg[1], max(c7 + 0.35, t7 + 0.3), nxt6)
                prev_end = e1
            a, b = int(max(e0 - t0, 0) * fs), int(max(e1 - t0, 0) * fs)
            xs = x[a:b] if b - a > int(0.05 * fs) else x
            level = 20 * np.log10(np.sqrt(np.mean(xs ** 2)) + 1e-9)
            evs.append(SpeechEvent(
                t0=float(e0), t1=float(e1), t_six=float(t6), t_seven=float(t7),
                dist=float(1 - sc), hit=hits and pr is not None,
                dist_neg=float(1 - max(p6.max(initial=0), p7.max(initial=0))),
                best=f"kws six {p6[pr[0]] if pr else p6.max(initial=0):.2f} "
                     f"seven {p7[pr[1]] if pr else p7.max(initial=0):.2f}"
                     + (f" ({n + 1}/{len(pairs)})" if len(pairs) > 1 else ""),
                level_db=float(level), pitch_st=pitch_range_st(xs, fs)))
        return evs

    def recognize(self, x, t0, fs=C.AUDIO_FS, seg=None, exclude=None):
        """Single-event version (tools / tests): the best phrase of the segment."""
        evs = self.recognize_all(x, t0, fs, seg)
        return min(evs, key=lambda e: e.dist)
