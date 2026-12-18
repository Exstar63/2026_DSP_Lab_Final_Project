"""Data passed between the parts of the app (agreed interfaces, build_plan.md section 10).

All times are seconds on the time.perf_counter() clock, with the webcam delay already
removed from video times (config.VIDEO_LATENCY_S), so audio and video times compare
directly."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SpeechEvent:
    """One detected utterance (produced by the speech part, speech.py)."""
    t0: float                    # utterance start (s)
    t1: float                    # utterance end (s)
    t_six: float = np.nan        # onset of "six" (s), NaN if unknown
    t_seven: float = np.nan      # onset of "seven" (s), NaN if unknown
    dist: float = np.nan         # DTW distance to the best template (lower = better)
    hit: bool = False            # True if dist is below the threshold ("six seven" said)
    level_db: float = np.nan     # optional: utterance loudness (dBFS), for the energy score
    label: str = ""              # optional: best-matching template / debug text


@dataclass
class MotionFeatures:
    """Motion analysis of one window of the two wrist signals (motion.analyse_window)."""
    t_center: float              # window centre (s)
    t0: float = np.nan           # window start / end (s)
    t1: float = np.nan
    corr: float = 0.0            # corr(yL, yR) after band-pass; -1 = anti-phase
    f0: float = np.nan           # waving frequency of the difference signal (Hz)
    sharp: float = 0.0           # spectral peak / mean in the band (rhythm regularity)
    ampL: float = 0.0            # RMS of the filtered wrist heights (shoulder widths)
    ampR: float = 0.0
    both_frac: float = 0.0       # fraction of frames with both wrists found
    peaksL: np.ndarray = field(default_factory=lambda: np.zeros(0))  # times of wrist tops (s)
    peaksR: np.ndarray = field(default_factory=lambda: np.zeros(0))
    waves: float = np.nan        # hand periods per "six seven" (set by fusion)
    ok: bool = False             # all gesture checks pass
    reason: str = ""             # first failed check (for the UI), "" if ok

    @property
    def amp(self) -> float:
        return min(self.ampL, self.ampR)


@dataclass
class ScoreResult:
    """One scored 67 (scoring.Scorer)."""
    t: float                     # time of the 67 (s)
    total: float                 # 0..100 before the combo multiplier
    points: int                  # points added (total x combo multiplier)
    combo: int                   # combo count after this hit
    parts: dict = field(default_factory=dict)  # sub-scores 0..100 by name
    waves: float = np.nan        # hand periods per "six seven"
    motion_only: bool = False    # True if scored without a speech event
