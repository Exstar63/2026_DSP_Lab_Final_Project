"""Speech side of 67 Meter: VAD segment -> MFCC + CMVN -> DTW against templates ->
SpeechEvent with the word onsets of "six" and "seven".

Templates live in data/templates/<speaker>/<label>_<nn>.wav (16 kHz mono, trimmed)
with a .json next to each: {"label", "speaker", "t_six", "t_seven", "onsets"}.
t_six / t_seven are seconds from the start of the wav (only for "six_seven").

Two recognisers with the same recognize(x, t0, fs, seg) -> SpeechEvent:
  Recognizer     DTW against our own templates
  KWSRecognizer  word classifier trained on Speech Commands (code/kws.py)
make_recognizer() picks one from config.SPEECH_METHOD.

Live:    SpeechWorker(stream).start(); events = worker.get_events()
Offline: detect_events(audio, fs, t_audio0, make_recognizer())   (same VAD + recogniser)"""
import glob
import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

import config as C
from dtw import dtw, map_frame
from mfcc import features
from vad import StreamingVAD, segments

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(ROOT, "data", "templates")


@dataclass
class SpeechEvent:
    """One finished speech segment. Times in seconds on the time.perf_counter()
    clock live, or on the session clock (t = 0 at recording start) offline."""
    t0: float                 # segment start
    t1: float                 # segment end
    t_six: float              # onset of "six"   (nan if not mapped)
    t_seven: float            # onset of "seven" (nan if not mapped)
    dist: float               # DTW distance to the nearest "six seven" template
    hit: bool                 # recognised as "six seven"
    dist_neg: float = np.inf  # distance to the nearest negative template
    best: str = ""            # name of the nearest template
    level_db: float = -120.0  # loudness of the segment (dBFS RMS)
    pitch_st: float = 0.0     # pitch range in semitones (5th-95th percentile)


# ---------------- templates ----------------
@dataclass
class Template:
    name: str
    label: str
    speaker: str
    feat: np.ndarray
    t_six: float = np.nan
    t_seven: float = np.nan
    extra: dict = field(default_factory=dict)


def load_templates(folder=TEMPLATE_DIR, fs=C.AUDIO_FS):
    """All templates under folder (any depth), features computed once."""
    out = []
    for wav in sorted(glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True)):
        meta_f = wav[:-4] + ".json"
        meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
        x, sr = sf.read(wav, dtype="float32")
        if x.ndim > 1:
            x = x[:, 0]
        if sr != fs:
            raise ValueError(f"{wav}: {sr} Hz, expected {fs} Hz")
        label = meta.get("label") or os.path.basename(wav).rsplit("_", 1)[0]
        speaker = meta.get("speaker") or os.path.basename(os.path.dirname(wav))
        out.append(Template(name=os.path.relpath(wav, folder), label=label, speaker=speaker,
                            feat=features(x, fs),
                            t_six=float(meta.get("t_six", np.nan) or np.nan),
                            t_seven=float(meta.get("t_seven", np.nan) or np.nan), extra=meta))
    return out


# ---------------- small helpers for the score ----------------
def pitch_range_st(x, fs=C.AUDIO_FS, fmin=80.0, fmax=400.0):
    """Pitch range in semitones from frame-wise autocorrelation (voiced frames only).
    Used by the scoring ("energy / excitement")."""
    flen, hop = int(0.04 * fs), int(0.01 * fs)
    lo, hi = int(fs / fmax), int(fs / fmin)
    f0s = []
    for s in range(0, len(x) - flen, hop):
        fr = x[s:s + flen] - np.mean(x[s:s + flen])
        r = np.correlate(fr, fr, "full")[flen - 1:]
        if r[0] <= 0:
            continue
        k = lo + np.argmax(r[lo:hi])
        if r[k] / r[0] > 0.5:                     # clearly periodic = voiced
            f0s.append(fs / k)
    if len(f0s) < 3:
        return 0.0
    p5, p95 = np.percentile(f0s, [5, 95])
    return float(12 * np.log2(p95 / p5))


def estimate_onsets(x, fs=C.AUDIO_FS):
    """Rough onsets of "six" and "seven" in a clean template, for a first guess:
    the start of the first and second fricative (high-ZCR) run. The /ks/ of "six"
    runs into the /s/ of "seven", so t_seven is early -> check with label_onsets.py."""
    hop = int(C.FRAME_HOP_S * fs)
    n = len(x) // hop
    fr = x[:n * hop].reshape(n, hop)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    sgn = np.signbit(fr)
    z = np.mean(sgn[:, 1:] != sgn[:, :-1], 1)
    loud = e > np.max(e) - 35
    fric = (z > C.VAD_ZCR_MIN) & loud
    runs, k = [], 0
    while k < n:
        if fric[k]:
            j = k
            while j + 1 < n and fric[j + 1]:
                j += 1
            if j - k >= 2:                         # at least 30 ms of hiss
                if runs and k - runs[-1][1] < 8:   # merge runs closer than 80 ms
                    runs[-1] = (runs[-1][0], j)
                else:
                    runs.append((k, j))
            k = j + 1
        else:
            k += 1
    t_six = runs[0][0] * hop / fs if runs else float(np.argmax(loud) * hop / fs)
    t_seven = runs[1][0] * hop / fs if len(runs) > 1 else np.nan
    return t_six, t_seven


# ---------------- recogniser ----------------
class Recognizer:
    def __init__(self, templates=None, threshold=C.DTW_THRESHOLD, reject_neg=C.DTW_REJECT_NEG):
        self.templates = load_templates() if templates is None else templates
        self.threshold = threshold
        self.reject_neg = reject_neg

    @property
    def n_pos(self):
        return sum(t.label == C.POS_LABEL for t in self.templates)

    def distances(self, feat, exclude=None):
        """DTW distance from feat to every template (skips the template named exclude)."""
        return [(dtw(feat, t.feat, with_path=False)[0], t) for t in self.templates
                if t.name != exclude]

    def recognize(self, x, t0, fs=C.AUDIO_FS, seg=None, exclude=None):
        """x = audio, t0 = time of its first sample, seg = (start, end) of the speech
        segment inside x (default: all of x; the context around it is cut off here).
        Returns a SpeechEvent."""
        x = np.asarray(x, float)
        if seg is not None:
            a, b = int(max(seg[0] - t0, 0) * fs), int(max(seg[1] - t0, 0) * fs)
            x, t0 = x[a:b], t0 + a / fs
        feat = features(x, fs)
        hop = C.FRAME_HOP_S
        d = self.distances(feat, exclude)
        pos = sorted([(di, t) for di, t in d if t.label == C.POS_LABEL], key=lambda p: p[0])
        neg = [di for di, t in d if t.label != C.POS_LABEL]
        d_pos = pos[0][0] if pos else np.inf
        d_neg = min(neg) if neg else np.inf
        best = min(d, key=lambda p: p[0])[1].name if d else ""
        hit = bool(d_pos < self.threshold and (not self.reject_neg or d_pos <= d_neg))
        # word onsets: map the labelled template onsets through the warping path of
        # the 3 nearest "six seven" templates, take the median
        six, seven = [], []
        for _, t in pos[:3]:
            if np.isnan(t.t_six) and np.isnan(t.t_seven):
                continue
            _, path = dtw(feat, t.feat)
            for tt, lst in ((t.t_six, six), (t.t_seven, seven)):
                if not np.isnan(tt):
                    lst.append(map_frame(path, int(round(tt / hop))) * hop)
        level = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
        return SpeechEvent(t0=t0, t1=t0 + len(x) / fs,
                           t_six=t0 + float(np.median(six)) if six else np.nan,
                           t_seven=t0 + float(np.median(seven)) if seven else np.nan,
                           dist=float(d_pos), hit=hit, dist_neg=float(d_neg), best=best,
                           level_db=float(level), pitch_st=pitch_range_st(x, fs))


def make_recognizer(method=None):
    """config.SPEECH_METHOD: "kws" (trained classifier) or "dtw" (templates).
    kws falls back to dtw when models/kws.joblib does not exist yet.
    Also sets config.SPEECH_DIST_RANGE (pronunciation score: distance -> 100..0),
    because KWS and DTW distances have different scales."""
    method = method or C.SPEECH_METHOD
    if method == "kws":
        try:
            from kws import KWSRecognizer
            rec = KWSRecognizer()
            # dist = 1 - min(p_six, p_seven): 1 - KWS_PERFECT_P -> 100 points,
            # 1 - word threshold (just recognised) -> 0 points
            C.SPEECH_DIST_RANGE = (1 - C.KWS_PERFECT_P, 1 - rec.word_th)
            return rec
        except FileNotFoundError as e:
            print(f"WARNING: {e}; using DTW templates instead")
    rec = Recognizer()
    C.SPEECH_DIST_RANGE = (C.DTW_PERFECT_FRAC * rec.threshold, rec.threshold)
    return rec


def recognize_segment(rec, x, t0, fs, seg):
    """All events of one segment: KWS can find several phrases, DTW gives one."""
    if hasattr(rec, "recognize_all"):
        return rec.recognize_all(x, t0, fs, seg=seg)
    return [rec.recognize(x, t0, fs, seg=seg)]


class PhraseDedup:
    """Neighbouring segments overlap a little (VAD padding / context), so the same
    "six" can be found twice: drop a hit whose "six" is within PHRASE_DEDUP_S of the
    last reported one."""
    def __init__(self):
        self.last = -np.inf

    def keep(self, ev):
        if not ev.hit or not np.isfinite(ev.t_six):
            return True
        if abs(ev.t_six - self.last) < C.PHRASE_DEDUP_S:
            return False
        self.last = ev.t_six
        return True


def detect_events(audio, fs, t_audio0, recognizer):
    """Offline: same VAD + recogniser on a whole recording (e.g. a session's audio.wav).
    t_audio0 = time of the first sample on the session clock (meta.json)."""
    audio = np.asarray(audio, float)
    ctx = int(C.KWS_CONTEXT_S * fs)
    out, dd = [], PhraseDedup()
    for s0, s1 in segments(audio, fs):
        c0, c1 = max(s0 - ctx, 0), min(s1 + ctx, len(audio))
        out += [e for e in recognize_segment(recognizer, audio[c0:c1], t_audio0 + c0 / fs, fs,
                                             (t_audio0 + s0 / fs, t_audio0 + s1 / fs)) if dd.keep(e)]
    return out


# ---------------- live worker ----------------
class SpeechWorker(threading.Thread):
    """Background thread: pulls new audio from an AudioStream every SPEECH_POLL_S,
    runs the VAD, and recognises each finished segment. Events go into a queue."""

    def __init__(self, stream, recognizer=None, keep_s=6.0):
        super().__init__(daemon=True)
        self.stream = stream
        self.fs = stream.fs
        self.rec = recognizer or make_recognizer()
        self.vad = StreamingVAD(self.fs)
        self.events = queue.Queue()
        self.buf = np.zeros(0)          # recent audio
        self.buf_start = 0              # absolute index of buf[0]
        self.n = 0                      # samples seen
        self.keep = int(keep_s * self.fs)
        self.t_idx0 = []                # estimates of the time of sample 0
        self.pending = []               # finished VAD segments waiting for their context
        self.dedup = PhraseDedup()
        self.running = True
        self.lock = threading.Lock()

    def time_of(self, idx):
        """perf_counter time of absolute sample index idx."""
        return float(np.median(self.t_idx0)) + idx / self.fs

    def reload_templates(self):
        """Key 't' in the app: re-read data/templates (or the KWS model) after
        re-recording on site."""
        rec = make_recognizer()
        with self.lock:
            self.rec = rec
        return rec.n_pos

    def run(self):
        while self.running:
            time.sleep(C.SPEECH_POLL_S)
            x, t_first = self.stream.read_new()
            if t_first is None or len(x) == 0:
                continue
            self.t_idx0.append(t_first - self.n / self.fs)
            self.t_idx0 = self.t_idx0[-100:]      # median of the last ~5 s of estimates
            self.buf = np.concatenate([self.buf, x])
            self.n += len(x)
            if len(self.buf) > self.keep:
                cut = len(self.buf) - self.keep
                self.buf = self.buf[cut:]
                self.buf_start += cut
            ctx = int(C.KWS_CONTEXT_S * self.fs)
            self.pending += self.vad.push(x)
            # wait until the context after the segment has arrived (offline has it too,
            # so live and offline give the same result); costs ~KWS_CONTEXT_S of delay
            while self.pending and self.pending[0][1] + ctx <= self.n:
                s0, s1 = self.pending.pop(0)
                a = max(s0 - ctx - self.buf_start, 0)
                b = min(s1 + ctx - self.buf_start, len(self.buf))
                if b - a <= 0:
                    continue
                with self.lock:
                    evs = recognize_segment(self.rec, self.buf[a:b], self.time_of(self.buf_start + a),
                                            self.fs, (self.time_of(s0), self.time_of(s1)))
                for ev in evs:
                    if self.dedup.keep(ev):
                        self.events.put(ev)

    def get_events(self):
        """All events since the last call (non-blocking)."""
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        self.running = False
