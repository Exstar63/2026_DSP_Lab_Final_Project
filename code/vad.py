"""Voice activity detection: cut the microphone stream into speech segments.

Per 10 ms frame we measure the short-time energy (dB) and the zero-crossing rate.
A frame is speech if its energy is VAD_ON_DB above the noise floor, or if it is a
high-ZCR frame (the /s/ at the start of "six" and "seven" is quiet but hissy) that
is at least VAD_ZCR_DB above the floor. A segment ends after VAD_HANGOVER_S of
non-speech. The same class is used live (fed block by block) and offline (fed the
whole recording at once), so both give the same segments."""
import numpy as np

import config as C


def frame_features(x, hop):
    """Energy (dB) and ZCR (crossings per sample) of consecutive hop-sized frames."""
    n = len(x) // hop
    fr = np.asarray(x[:n * hop], float).reshape(n, hop)
    e_db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    sgn = np.signbit(fr)
    zcr = np.mean(sgn[:, 1:] != sgn[:, :-1], axis=1)
    return e_db, zcr


class StreamingVAD:
    """Feed samples with push(); get finished segments as (s0, s1) sample indices
    counted from the first sample ever pushed (s1 exclusive)."""

    def __init__(self, fs=C.AUDIO_FS):
        self.fs = fs
        self.hop = int(round(C.FRAME_HOP_S * fs))           # 10 ms frames
        self.n_noise = int(round(C.VAD_NOISE_S / C.FRAME_HOP_S))
        self.hang = int(round(C.VAD_HANGOVER_S / C.FRAME_HOP_S))
        self.pad = int(round(C.VAD_PAD_S * fs))
        self.min_len = int(round(C.SEG_MIN_S * fs))
        self.max_frames = int(round(C.SEG_MAX_S / C.FRAME_HOP_S))
        self.rest = np.zeros(0)       # samples not yet forming a full frame
        self.k = 0                    # index of the next frame
        self.noise_e = []             # energies of the first frames (floor estimate)
        self.floor = None             # noise floor (dB)
        self.start = None             # first speech frame of the open segment
        self.last = None              # last speech frame of the open segment
        self.seg_e = []               # (frame, energy) inside the open segment
        self.trace = []               # (frame, e_db, zcr, is_speech) for plots

    def is_speech(self, e, z):
        if self.floor is None:
            return False
        return e > self.floor + C.VAD_ON_DB or (z > C.VAD_ZCR_MIN and e > self.floor + C.VAD_ZCR_DB)

    def push(self, x):
        """Add new samples; returns the list of segments that finished."""
        x = np.concatenate([self.rest, np.asarray(x, float)])
        e_db, zcr = frame_features(x, self.hop)
        self.rest = x[len(e_db) * self.hop:]
        out = []
        for e, z in zip(e_db, zcr):
            k = self.k
            self.k += 1
            if self.floor is None:                       # still learning the floor
                self.noise_e.append(e)
                if len(self.noise_e) >= self.n_noise:
                    self.floor = max(float(np.median(self.noise_e)), C.VAD_FLOOR_MIN_DB)
                self.trace.append((k, e, z, False))
                continue
            sp = self.is_speech(e, z)
            self.trace.append((k, e, z, sp))
            if sp:
                if self.start is None:
                    self.start = k
                    self.seg_e = []
                self.last = k
            elif self.start is None:
                # silence: let the floor follow slow changes of the room noise
                self.floor = max(C.VAD_FLOOR_ALPHA * self.floor + (1 - C.VAD_FLOOR_ALPHA) * e,
                                 C.VAD_FLOOR_MIN_DB)
            if self.start is not None:
                self.seg_e.append((k, e))
                if k - self.last >= self.hang:          # silence long enough -> close
                    out += self._close(self.last + 1)
                elif k - self.start >= self.max_frames:  # too long -> split at a dip
                    out += self._split()
        return out

    def _close(self, end_frame):
        s0 = max(self.start * self.hop - self.pad, 0)
        s1 = end_frame * self.hop + self.pad
        self.start = self.last = None
        self.seg_e = []
        return [(s0, s1)] if s1 - s0 >= self.min_len else []

    def _split(self):
        """Speech longer than SEG_MAX_S (people say "six seven six seven ..."): cut at
        the quietest frame of the second half, start a new segment right after it."""
        ks = np.array([k for k, _ in self.seg_e])
        es = np.array([e for _, e in self.seg_e])
        half = ks >= self.start + self.max_frames // 2
        cut = int(ks[half][np.argmin(es[half])])
        s0 = max(self.start * self.hop - self.pad, 0)
        s1 = cut * self.hop
        self.seg_e = [(k, e) for k, e in self.seg_e if k > cut]
        self.start = cut + 1
        return [(s0, s1)] if s1 - s0 >= self.min_len else []

    def flush(self):
        """End of the stream: close an open segment."""
        if self.start is None:
            return []
        return self._close(self.last + 1)


def segments(x, fs=C.AUDIO_FS):
    """Offline: all speech segments of a recording as (s0, s1) sample indices."""
    vad = StreamingVAD(fs)
    segs = vad.push(x) + vad.flush()
    return [(s0, min(s1, len(x))) for s0, s1 in segs]
