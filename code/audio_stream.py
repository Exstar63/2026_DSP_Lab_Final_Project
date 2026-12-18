"""Live microphone input with timestamps on the time.perf_counter() clock.

The sounddevice callback runs in PortAudio's thread and only appends each block
with its time; readers call read_new() to get all samples since their last call,
together with the perf_counter time of the first of those samples."""
import threading
import time

import numpy as np
import sounddevice as sd

import config as C
from devices import resolve_mic


class AudioStream:
    def __init__(self, mic=None, fs=C.AUDIO_FS, block=C.AUDIO_BLOCK, keep_s=10.0):
        self.fs = fs
        self.mic, self.mic_name = resolve_mic(mic)
        self.lock = threading.Lock()
        self.blocks = []              # (samples, t_first_sample)
        self.keep = int(keep_s * fs / block) + 1
        self.pos = 0                  # samples handed out so far by read_new()
        self.total = 0                # samples received so far
        self.base = 0                 # absolute index of the first sample in self.blocks
        self.stream = sd.InputStream(device=self.mic, samplerate=fs, channels=1,
                                     blocksize=block, dtype="float32", callback=self._cb)

    def _cb(self, indata, frames, time_info, status):
        now = time.perf_counter()
        adc = time_info.inputBufferAdcTime
        if adc and adc > 0 and time_info.currentTime > 0:
            # PortAudio clock -> perf_counter: currentTime is "now" on the PortAudio clock
            t0 = adc + (now - time_info.currentTime)              # driver ADC time
        else:
            t0 = now - frames / self.fs - self.stream.latency      # fallback estimate
        with self.lock:
            self.blocks.append((indata[:, 0].copy(), t0))
            self.total += frames
            if len(self.blocks) > self.keep:                      # forget old audio
                self.base += len(self.blocks[0][0])
                self.blocks.pop(0)

    def start(self):
        self.stream.start()
        return self

    def stop(self):
        self.stream.stop()
        self.stream.close()

    def read_new(self):
        """(samples, t_first) of everything received since the last call.
        t_first is the median-smoothed time of the first returned sample."""
        with self.lock:
            blocks = list(self.blocks)
            base, total = self.base, self.total
        if total <= self.pos or not blocks:
            return np.zeros(0, np.float32), None
        start = max(self.pos, base)
        x = np.concatenate([b[0] for b in blocks])[start - base:]
        # each block says when its first sample was taken; the median over blocks of
        # (t_block - index / fs) is one stable "time of sample 0" -> less jitter
        idx = base + np.cumsum([0] + [len(b[0]) for b in blocks[:-1]])
        t_sample0 = float(np.median(np.array([b[1] for b in blocks]) - idx / self.fs))
        self.pos = total
        return x, t_sample0 + start / self.fs

    def level_db(self, seconds=0.3):
        """Level of the last `seconds` of audio in dBFS (for an on-screen meter)."""
        with self.lock:
            n = max(1, int(seconds * self.fs / C.AUDIO_BLOCK))
            parts = [b[0] for b in self.blocks[-n:]]
        if not parts:
            return -120.0
        x = np.concatenate(parts)
        return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
