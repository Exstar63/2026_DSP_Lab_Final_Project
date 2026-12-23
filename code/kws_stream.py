"""Streaming keyword spotting: phrases read straight from the classifier's output.

Why: the energy-based VAD needs the voice to be clearly louder than the room. On the
laptop mic (noise floor ~ -36 dB) the second half of a chant was only ~4 dB above
it and 3 of 4 phrases never became a VAD segment, while the KWS classifier (trained
with noise down to 0 dB SNR) still recognised every word. In a loud demo room the
same would happen, so here the classifier runs on the stream without a VAD gate.

How:
1. Every KWS_STREAM_HOP_S the newest KWS_WIN_S of audio is one window, featurised exactly
   like the training clips (kws.clip_features: Lab 9 MFCC, 78 x 13) -> p(six),
   p(seven), p(other), p(noise) at the window centre.
2. A "word" is a run of windows with p >= KWS_RUN_ON lasting at least KWS_RUN_MIN_N
   windows and peaking above the word threshold. Its onset = the rising crossing of
   KWS_RUN_ON (linear interpolation between windows) + a per-word offset measured on
   our recordings (KWS_EDGE_OFFSET: the "seven" edge comes ~0.1 s late because "six"
   still fills most of the window).
3. Every "seven" is paired with the latest unpaired "six" 0.15-0.8 s before it
   -> one SpeechEvent (hit). A "six" that gets no "seven" within KWS_UNPAIRED_S, a
   "seven" with no "six", or a long "other" run -> a non-hit event (wrong words).

Measured (12/20, two chant takes, reference = /s/ hiss onsets in the spectrogram):
laptop-mic take 10 of 10 phrases (VAD pipeline: 7, partly mis-paired), w300 take 6 of 6;
onset error six ~0 +- 75 ms, seven ~0 +- 50 ms after the offset.

Live: KWSStreamWorker(stream).start(); events = worker.get_events()
Offline: detect_phrases(audio, fs, t_audio0) -> list of SpeechEvent (same tracker)."""
import queue
import threading
import time

import numpy as np

import config as C
from kws import WIN, load_model
from mfcc import mfcc


class WindowClassifier:
    """KWS model on fixed KWS_WIN_S windows (same features as in training)."""

    def __init__(self, model=None):
        self.m = model or load_model()
        if self.m is None:
            raise FileNotFoundError(f"{C.KWS_MODEL} not found -> run tools/train_kws.py")
        self.classes = list(self.m["classes"])
        self.word_th = C.KWS_WORD_TH

    def probs(self, windows):
        """windows: (n, WIN) samples -> (n, n_classes) probabilities."""
        X = np.stack([mfcc(np.asarray(w, float)).reshape(-1) for w in windows])
        return self.m["model"].predict_proba(self.m["scaler"].transform(X))


class PhraseTracker:
    """Online: push(t_centre, probs) in time order -> finished SpeechEvents."""

    def __init__(self, classes, word_th, audio_of=None):
        self.ci = {c: classes.index(c) for c in ("six", "seven", "other")}
        self.word_th = word_th
        self.audio_of = audio_of          # callable(t0, t1) -> samples, for level / pitch
        self.run = {w: None for w in self.ci}    # open run: [t_edge, t_last, p_max, n]
        self.prev = {w: (None, 0.0) for w in self.ci}  # previous (t, p) per class
        self.sixes = []                   # unpaired "six" words: (t_on, p_max)
        self.last_pair_t7 = -np.inf
        self.last_seven_end = -np.inf     # end of the last "seven" run (chant context)
        self.levels = []                  # recent 10 ms frame levels (dB) -> room-noise floor

    # ---- words from runs ----
    def _update_runs(self, t, p):
        words = []
        for w, i in self.ci.items():
            pi = float(p[i])
            tp, pp = self.prev[w]
            r = self.run[w]
            if pi >= C.KWS_RUN_ON:
                if r is None:             # rising crossing: interpolate between windows
                    if tp is not None and pp < C.KWS_RUN_ON:
                        te = tp + (C.KWS_RUN_ON - pp) / (pi - pp) * (t - tp)
                    else:
                        te = t
                    self.run[w] = [te, t, pi, 1, 0]
                else:
                    r[1], r[2], r[3], r[4] = t, max(r[2], pi), r[3] + 1, 0
            elif r is not None and r[4] + 1 < getattr(C, "KWS_RUN_GAP_N", 1):
                r[4] += 1                 # short dip: keep the run open (one word, not two)
            elif r is not None:           # run ended
                n_min = C.KWS_RUN_MIN_N.get(w, 2) if isinstance(C.KWS_RUN_MIN_N, dict) else C.KWS_RUN_MIN_N
                strong1 = r[3] == 1 and r[2] >= getattr(C, "KWS_SINGLE_P", 2.0)
                if (r[3] >= n_min or strong1) and r[2] >= self.word_th:
                    off = C.KWS_EDGE_OFFSET.get(w, 0.0)
                    if w == "six" and r[0] - self.last_seven_end > C.KWS_CHAIN_S:
                        off = C.KWS_SIX_ISOLATED_OFFSET          # "six" after silence
                    words.append((w, r[0] + off, r[1], r[2], r[3]))
                    if w == "seven":                     # only real words count as chant
                        self.last_seven_end = r[1]
                self.run[w] = None
            self.prev[w] = (t, pi)
        return words

    def _floor(self):
        """Room-noise floor: 10th percentile of the last ~10 s of 10 ms frame levels
        (frames, not 0.8 s windows: in a continuous chant every window holds speech,
        but the short gaps between words still reach the room level)."""
        return float(np.percentile(self.levels, getattr(C, "KWS_FLOOR_PCT", 10))) if len(self.levels) >= 100 else -np.inf

    def _event(self, t6, t7, p, hit, label):
        from events import SpeechEvent
        t0 = (t6 if np.isfinite(t6) else t7) - 0.05
        t1 = (t7 if np.isfinite(t7) else t6) + 0.40
        level = np.nan
        if self.audio_of is not None:
            x = self.audio_of(t0, t1)
            if x is not None and len(x) > 0:
                level = float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9))
        # a lone word not clearly louder than the room is the classifier hearing a word in
        # the noise (w300 hum, clothes): seen as lone "six" at -44..-46 dB in a silent take.
        # Only non-hit events are gated (they only show "wrong words"); pairs are robust.
        if not hit and np.isfinite(level) and level < self._floor() + C.KWS_MIN_SNR_DB:
            return None
        # a phrase must also stand out from the room: in a crowded hall the classifier
        # finds "six seven" in the background chatter (12/21 demo: median 5 dB over the
        # floor, our own phrases >= 8 dB). Those are dropped, not shown.
        if hit and np.isfinite(level) and level < self._floor() + getattr(C, "KWS_HIT_MIN_SNR_DB", -np.inf):
            return None
        return SpeechEvent(t0=float(t0), t1=float(t1), t_six=float(t6), t_seven=float(t7),
                           dist=float(1 - p), hit=hit, level_db=level, label=label)

    def _ev(self, *a):
        e = self._event(*a)
        return [e] if e is not None else []

    def push(self, t, p):
        out = []
        if self.audio_of is not None:                    # newest audio -> 10 ms frame levels
            x = self.audio_of(t + 0.4 - C.KWS_STREAM_HOP_S, t + 0.4)
            if x is not None and len(x) >= 160:
                fr = np.asarray(x[:len(x) // 160 * 160]).reshape(-1, 160)
                self.levels += list(10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12))
                self.levels = self.levels[-1000:]
        for w, t_on, t_end, pmax, n in self._update_runs(t, p):
            if w == "six":
                self.sixes.append((t_on, pmax))
            elif w == "seven":
                lo, hi = C.KWS_PAIR_GAP_S
                cand = [s for s in self.sixes if lo <= t_on - s[0] <= hi and s[0] > self.last_pair_t7 - 0.05]
                if cand:
                    s = cand[-1]                                   # latest "six" before it
                    for old in self.sixes:                         # older unpaired sixes: misses
                        if old[0] < s[0]:
                            out.extend(self._ev(old[0], np.nan, old[1], False, "six without seven"))
                    self.sixes = [x for x in self.sixes if x[0] > s[0]]
                    self.last_pair_t7 = t_on
                    out.extend(self._ev(s[0], t_on, min(s[1], pmax), True,
                                           f"kws six {s[1]:.2f} seven {pmax:.2f}"))
                elif n >= 2:                  # a 1-window "seven" only counts inside a phrase
                    out.extend(self._ev(np.nan, t_on, pmax, False, "seven without six"))
            elif w == "other" and t_end - t_on >= C.KWS_OTHER_MIN_S:
                out.extend(self._ev(t_on, np.nan, pmax, False, "other words"))
        # a "six" that waited too long for its "seven"
        stale = [s for s in self.sixes if t - s[0] > C.KWS_UNPAIRED_S]
        for s in stale:
            out.extend(self._ev(s[0], np.nan, s[1], False, "six without seven"))
        self.sixes = [s for s in self.sixes if s not in stale]
        return out


def detect_phrases(audio, fs, t_audio0, model=None):
    """Offline: the same windows + tracker over a whole recording."""
    clf = WindowClassifier(model)
    audio = np.asarray(audio, float)
    hop = int(round(C.KWS_STREAM_HOP_S * fs))
    starts = range(0, len(audio) - WIN + 1, hop)
    audio_of = lambda t0, t1: audio[max(int((t0 - t_audio0) * fs), 0):max(int((t1 - t_audio0) * fs), 0)]
    tr = PhraseTracker(clf.classes, clf.word_th, audio_of)
    out = []
    starts = list(starts)
    for k in range(0, len(starts), 64):                           # batches of windows
        ss = starts[k:k + 64]
        P = clf.probs([audio[s:s + WIN] for s in ss])
        for s, p in zip(ss, P):
            out += tr.push(t_audio0 + (s + WIN / 2) / fs, p)
    return out


class KWSStreamWorker(threading.Thread):
    """Live: pulls audio from a stream with read_new() (audio_stream.AudioStream or
    speech_plugin.FeedStream), classifies a window every KWS_STREAM_HOP_S, tracks phrases."""

    def __init__(self, stream, model=None):
        super().__init__(daemon=True)
        self.stream = stream
        self.fs = stream.fs
        self.clf = WindowClassifier(model)
        self.hop = int(round(C.KWS_STREAM_HOP_S * self.fs))
        self.buf = np.zeros(0)            # recent audio
        self.buf_start = 0                # absolute index of buf[0]
        self.n = 0                        # samples received
        self.next_start = 0               # absolute index of the next window start
        self.t_idx0 = []                  # estimates of the time of sample 0
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.running = True
        self.tracker = PhraseTracker(self.clf.classes, self.clf.word_th, self._audio_of)
        self.threshold = self.clf.word_th
        self.n_pos = 1

    def time_of(self, idx):
        return float(np.median(self.t_idx0)) + idx / self.fs

    def _audio_of(self, t0, t1):
        if not self.t_idx0:
            return None
        t_s0 = float(np.median(self.t_idx0))
        a = int(round((t0 - t_s0) * self.fs)) - self.buf_start
        b = int(round((t1 - t_s0) * self.fs)) - self.buf_start
        return self.buf[max(a, 0):max(b, 0)]

    def reload_templates(self):
        """Key 't' in the app: reload models/kws.joblib (e.g. after retraining)."""
        with self.lock:
            self.clf = WindowClassifier()
        return 1

    def run(self):
        keep = int(4.0 * self.fs)
        while self.running:
            time.sleep(C.SPEECH_POLL_S)
            x, t_first = self.stream.read_new()
            if t_first is None or len(x) == 0:
                continue
            self.t_idx0.append(t_first - self.n / self.fs)
            self.t_idx0 = self.t_idx0[-100:]
            self.buf = np.concatenate([self.buf, np.asarray(x, float)])
            self.n += len(x)
            # all complete windows that are now available
            starts = []
            while self.next_start + WIN <= self.n:
                starts.append(self.next_start)
                self.next_start += self.hop
            if starts:
                wins = [self.buf[s - self.buf_start:s - self.buf_start + WIN] for s in starts]
                with self.lock:
                    P = self.clf.probs(wins)
                for s, p in zip(starts, P):
                    for ev in self.tracker.push(self.time_of(s + WIN / 2), p):
                        self.events.put(ev)
            if len(self.buf) > keep:                               # forget old audio
                cut = min(len(self.buf) - keep, self.next_start - self.buf_start)
                if cut > 0:
                    self.buf = self.buf[cut:]
                    self.buf_start += cut

    def get_events(self):
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        self.running = False
