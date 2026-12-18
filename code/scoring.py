"""Score one 67 from its motion features (+ speech event) and keep the combo.

Every part is mapped to 0..100 with a fixed range from config, so each number has a
physical meaning (correlation, Hz, shoulder widths, dB, ms) that can be explained in
the report. Parts that cannot be computed (e.g. no speech yet) are left out of the
weighted mean instead of counting as 0."""
import numpy as np

import config as C
from events import ScoreResult


def _lin(x, lo, hi):
    """Map x linearly from [lo, hi] to [0, 1], clipped."""
    if x is None or not np.isfinite(x) or hi == lo:
        return np.nan
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def sync_error(ev, mf):
    """Mean time error (s) between the word onsets and the wrist tops.

    "six" should land on a top of one hand and "seven" on a top of the other hand;
    both assignments (six->L, seven->R and the reverse) are tried and the better one
    is kept. NaN if onsets or peaks are missing."""
    if ev is None or not (np.isfinite(ev.t_six) and np.isfinite(ev.t_seven)):
        return np.nan
    if len(mf.peaksL) == 0 or len(mf.peaksR) == 0:
        return np.nan
    near = lambda tt, pk: float(np.min(np.abs(pk - tt)))
    e1 = 0.5 * (near(ev.t_six, mf.peaksL) + near(ev.t_seven, mf.peaksR))
    e2 = 0.5 * (near(ev.t_six, mf.peaksR) + near(ev.t_seven, mf.peaksL))
    return min(e1, e2)


def period_cv(mf):
    """Rhythm stability: coefficient of variation of the stroke period, from the
    intervals between successive tops of each wrist (both hands pooled).
    0 = perfectly regular. NaN if fewer than 2 intervals."""
    d = np.concatenate([np.diff(mf.peaksL), np.diff(mf.peaksR)])
    if len(d) < 2:
        return np.nan
    return float(np.std(d) / np.mean(d))


def waves_score(w):
    """Hand periods per "six seven" -> 0..100, piecewise linear through
    config.WAVES_POINTS (1.5 -> 40, 2 -> 70, 3+ -> 100), from 0 at 0 waves."""
    if not np.isfinite(w):
        return np.nan
    xs = [0.0] + [x for x, _ in C.WAVES_POINTS]
    ys = [0.0] + [y for _, y in C.WAVES_POINTS]
    return float(np.interp(w, xs, ys))


def score_parts(mf, ev=None):
    """Sub-scores 0..100 (NaN = not available)."""
    p = {}
    p["antiphase"] = 100 * _lin(-mf.corr, -C.CORR_PASS, -C.CORR_PERFECT)
    p["waves"] = waves_score(mf.waves)
    p["amplitude"] = 100 * _lin(mf.amp, *C.AMP_RANGE)
    p["rhythm"] = 100 * (1 - _lin(period_cv(mf), *C.PERIOD_CV_RANGE))
    p["pronunciation"] = np.nan
    p["energy"] = np.nan
    p["sync"] = np.nan
    if ev is not None:
        good, thr = C.SPEECH_DIST_RANGE
        if good is not None and thr is not None:
            p["pronunciation"] = 100 * _lin(-ev.dist, -thr, -good)
        elif ev.hit:
            p["pronunciation"] = 100.0           # no calibration yet: a hit is a hit
        p["energy"] = 100 * _lin(ev.level_db, *C.LEVEL_RANGE_DB)
        e = sync_error(ev, mf)
        if np.isfinite(e) and np.isfinite(mf.f0):
            quarter = 0.25 / mf.f0               # a quarter period off = 0 points
            p["sync"] = 100 * (1 - min(e / quarter, 1.0))
    return p


class Scorer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_points = 0
        self.combo = 0
        self.best_combo = 0
        self.count = 0
        self.t_last = -np.inf
        self.history = []                        # ScoreResult list

    def score(self, t, mf, ev=None):
        parts = score_parts(mf, ev)
        w = {k: C.SCORE_WEIGHTS[k] for k, v in parts.items() if np.isfinite(v)}
        total = sum(parts[k] * w[k] for k in w) / sum(w.values()) if w else 0.0
        self.combo = self.combo + 1 if t - self.t_last <= C.COMBO_GAP_S else 1
        self.best_combo = max(self.best_combo, self.combo)
        mult = min(1 + C.COMBO_STEP * (self.combo - 1), C.COMBO_MAX_MULT)
        pts = int(round(total * mult))
        self.total_points += pts
        self.count += 1
        self.t_last = t
        r = ScoreResult(t=t, total=total, points=pts, combo=self.combo, parts=parts,
                        motion_only=ev is None, waves=mf.waves)
        self.history.append(r)
        return r

    def tick(self, t):
        """Drop the combo when no 67 came for COMBO_GAP_S."""
        if self.combo and t - self.t_last > C.COMBO_GAP_S:
            self.combo = 0
