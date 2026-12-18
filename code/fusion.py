"""Fusion: decide when a 67 happened, from speech events + the motion buffer.

With speech (normal mode): each SpeechEvent waits until the motion buffer covers
[t0 - pad, t1 + pad]; then that window is analysed. hit + gesture ok -> scored 67;
otherwise a "miss" with the reason (shown in the UI).
Motion-only mode (until the speech part is plugged in, or as a demo fallback): a 67
counts when the gesture passes for MOTION_ONLY_HOLD_S, at most once per
MOTION_ONLY_PERIOD_S."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

import config as C
from events import SpeechEvent, MotionFeatures, ScoreResult


@dataclass
class Outcome:
    kind: str                         # "hit", "miss" or "hint"
    t: float
    text: str
    result: Optional[ScoreResult] = None
    motion: Optional[MotionFeatures] = None
    speech: Optional[SpeechEvent] = None


class Fusion:
    def __init__(self, buffer, scorer, motion_only=False):
        self.buf = buffer
        self.scorer = scorer
        self.motion_only = motion_only
        self.pending = []                  # SpeechEvents waiting for motion data
        self.ok_since = None               # start of the current run of passing windows
        self.t_last_motion_only = -np.inf
        self.t_last_speech_hit = -np.inf
        self.t_last_hint = -np.inf

    def add_speech(self, ev: SpeechEvent):
        self.pending.append(ev)

    def _window(self, ev):
        """Motion window around an utterance: utterance +/- pad, at least MOTION_WIN_S."""
        t0, t1 = ev.t0 - C.FUSION_PAD_S, ev.t1 + C.FUSION_PAD_S
        if t1 - t0 < C.MOTION_WIN_S:
            mid = 0.5 * (t0 + t1)
            t0, t1 = mid - C.MOTION_WIN_S / 2, mid + C.MOTION_WIN_S / 2
        return t0, t1

    def update(self, t_now):
        """Call every frame. Returns a list of Outcomes (usually empty)."""
        out = []
        self.scorer.tick(t_now)
        latest = self.buf.latest()

        # ---- speech events whose motion window is complete ----
        still = []
        for ev in self.pending:
            t0, t1 = self._window(ev)
            if self.buf.t_latest < t1:
                if t_now - ev.t1 < 5.0:            # wait (drop if video stalls > 5 s)
                    still.append(ev)
                continue
            mf = self.buf.analyse(t0, t1)
            if ev.hit and mf.ok:
                r = self.scorer.score(0.5 * (ev.t0 + ev.t1), mf, ev)
                self.t_last_speech_hit = t_now
                out.append(Outcome("hit", t_now, "67!", r, mf, ev))
            elif ev.hit:
                out.append(Outcome("miss", t_now, f"said it, but {mf.reason}", None, mf, ev))
            elif mf.ok:
                out.append(Outcome("miss", t_now, "nice moves, wrong words", None, mf, ev))
        self.pending = still

        # ---- motion-only 67s / hints ----
        if latest.ok:
            if self.ok_since is None:
                self.ok_since = latest.t1
        else:
            self.ok_since = None
        held = (latest.t1 - self.ok_since) if self.ok_since is not None else 0.0
        if self.motion_only:
            if held >= C.MOTION_ONLY_HOLD_S and t_now - self.t_last_motion_only >= C.MOTION_ONLY_PERIOD_S:
                r = self.scorer.score(latest.t_center, latest, None)
                self.t_last_motion_only = t_now
                out.append(Outcome("hit", t_now, "67!", r, latest, None))
        elif held >= C.HINT_AFTER_S and t_now - self.t_last_speech_hit > C.HINT_AFTER_S \
                and t_now - self.t_last_hint > C.HINT_AFTER_S:
            self.t_last_hint = t_now
            out.append(Outcome("hint", t_now, 'say "six seven"!', None, latest, None))
        return out
