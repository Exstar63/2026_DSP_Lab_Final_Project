"""Fusion: decide when a 67 happened, from speech events + the motion buffer.

With speech (normal mode): each SpeechEvent waits until the motion buffer covers
[t0 - pad, t1 + pad]; then that window is analysed. hit + gesture ok + enough waves
-> scored 67; otherwise a "miss" with the reason (shown in the UI).

Waves per "six seven" = hand periods (instantaneous phase of yL - yR, motion.wave_cycles)
over one speech cycle: from the previous "six" to this "six" when the previous hit is
at most CYCLE_MAX_S back; otherwise (first of a chain) over CYCLE_DEFAULT_S centred on
the utterance. A 67 needs at least WAVES_PASS (1.5) waves.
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
        self.prev_six = -np.inf           # "six" onset of the previous recognised phrase
        self.hit_times = []               # onsets of recognised phrases (for NONHIT_NEAR_S)

    def add_speech(self, ev: SpeechEvent):
        self.pending.append(ev)
        if ev.hit:
            self.hit_times.append(ev.t_six if np.isfinite(ev.t_six) else ev.t0)
            self.hit_times = self.hit_times[-20:]

    def reset(self, t_now):
        """New round: forget pending phrases, the "six" chain and the gesture run."""
        self.pending = []
        self.prev_six = -np.inf
        self.hit_times = []
        self.ok_since = None
        self.t_last_motion_only = t_now
        self.t_last_speech_hit = t_now
        self.t_last_hint = t_now

    def _window(self, ev):
        """Motion window around an utterance: utterance +/- pad, at least MOTION_WIN_S."""
        t0, t1 = ev.t0 - C.FUSION_PAD_S, ev.t1 + C.FUSION_PAD_S
        if t1 - t0 < C.MOTION_WIN_S:
            mid = 0.5 * (t0 + t1)
            t0, t1 = mid - C.MOTION_WIN_S / 2, mid + C.MOTION_WIN_S / 2
        return t0, t1

    def _waves(self, ev):
        """Hand periods during this speech cycle (see module docstring)."""
        t_six = ev.t_six if np.isfinite(ev.t_six) else ev.t0
        if t_six - self.prev_six <= C.CYCLE_MAX_S:
            w0, w1 = self.prev_six, t_six                        # previous "six" -> this "six"
        else:
            if np.isfinite(ev.t_six) and np.isfinite(ev.t_seven):
                mid = 0.5 * (ev.t_six + ev.t_seven)
            else:
                mid = 0.5 * (ev.t0 + ev.t1)
            w0, w1 = mid - C.CYCLE_DEFAULT_S / 2, mid + C.CYCLE_DEFAULT_S / 2
        return self.buf.cycles(w0, w1), t_six

    def update(self, t_now, allow_new=True):
        """Call every frame. Returns a list of Outcomes (usually empty).
        allow_new=False (game grace period): only finish pending speech events, no
        motion-only 67s or hints."""
        out = []
        self.scorer.tick(t_now)
        latest = self.buf.latest()

        # ---- speech events whose motion window is complete ----
        still = []
        for ev in self.pending:
            t0, t1 = self._window(ev)
            if not ev.hit:
                # wait to see whether a recognised phrase is close by (then it is a
                # drop-out inside a chant, not wrong words)
                if t_now < ev.t1 + C.NONHIT_NEAR_S:
                    still.append(ev)
                    continue
                if any(abs(h - ev.t0) < C.NONHIT_NEAR_S for h in self.hit_times):
                    continue
            if self.buf.t_latest < t1:
                if t_now - ev.t1 < 5.0:            # wait (drop if video stalls > 5 s)
                    still.append(ev)
                continue
            mf = self.buf.analyse(t0, t1)
            if ev.hit:
                t_s = ev.t_six if np.isfinite(ev.t_six) else ev.t0
                if 0 <= t_s - self.prev_six < C.CYCLE_MIN_S:
                    continue                                     # same phrase reported twice
            if ev.hit:
                mf.waves, t_six = self._waves(ev)
                self.prev_six = t_six                            # chain on every recognised phrase
            enough = np.isfinite(mf.waves) and mf.waves >= C.WAVES_PASS
            if ev.hit and mf.ok and enough:
                r = self.scorer.score(0.5 * (ev.t0 + ev.t1), mf, ev)
                self.t_last_speech_hit = t_now
                out.append(Outcome("hit", t_now, "67!", r, mf, ev))
            elif ev.hit and mf.ok:
                out.append(Outcome("miss", t_now, f"only {mf.waves:.2f} waves (need {C.WAVES_PASS})",
                                   None, mf, ev))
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
        if not allow_new:
            return out
        if self.motion_only:
            if held >= C.MOTION_ONLY_HOLD_S and t_now - self.t_last_motion_only >= C.MOTION_ONLY_PERIOD_S:
                # no speech rhythm here: count waves over a nominal 1 s cycle
                latest.waves = self.buf.cycles(latest.t1 - C.CYCLE_DEFAULT_S, latest.t1)
                if not (np.isfinite(latest.waves) and latest.waves >= C.WAVES_PASS):
                    return out
                r = self.scorer.score(latest.t_center, latest, None)
                self.t_last_motion_only = t_now
                out.append(Outcome("hit", t_now, "67!", r, latest, None))
        elif held >= C.HINT_AFTER_S and t_now - self.t_last_speech_hit > C.HINT_AFTER_S \
                and t_now - self.t_last_hint > C.HINT_AFTER_S:
            self.t_last_hint = t_now
            out.append(Outcome("hint", t_now, 'say "six seven"!', None, latest, None))
        return out
