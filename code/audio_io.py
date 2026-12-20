"""Live microphone input with timestamps on the time.perf_counter() clock.

Each callback block is passed on as (samples, t_first) where t_first is the estimated
time of its first sample. Same timing model as tools/record_session.py: the driver on
our laptop gives no ADC times, so block time = callback time - block length - input
latency; a running median over recent blocks removes the callback jitter."""
import collections
import threading
import time

import numpy as np
import sounddevice as sd

import config as C


class AudioInput:
    def __init__(self, device=None, on_block=None, fs=C.AUDIO_FS, block=C.AUDIO_BLOCK):
        self.fs = fs
        self.on_block = on_block            # callable(samples float32, t_first) or None
        self.n_total = 0                    # samples received so far
        self._est = collections.deque(maxlen=100)   # estimates of the stream start time
        self._level = collections.deque(maxlen=max(1, int(0.3 * fs / block)))  # for the meter
        self._lock = threading.Lock()
        self.overflows = 0                  # blocks the sound card dropped (CPU too busy)
        self.keep_all = False               # app --record: keep every block for audio.wav
        self.blocks = []                    # (samples, t_first) when keep_all
        self.stream = sd.InputStream(device=device, samplerate=fs, channels=1, blocksize=block,
                                     dtype="float32", callback=self._cb)

    def _cb(self, indata, frames, time_info, status):
        t_cb = time.perf_counter()
        if status and status.input_overflow:
            self.overflows += 1
        x = indata[:, 0].copy()
        self.n_total += frames
        # estimate of "time of sample 0": callback time - samples so far / fs - latency
        self._est.append(t_cb - self.n_total / self.fs - self.stream.latency)
        t0 = float(np.median(self._est))
        t_first = t0 + (self.n_total - frames) / self.fs
        with self._lock:
            self._level.append(float(np.mean(x ** 2)))
            if self.keep_all:
                self.blocks.append((x, t_first))
        if self.on_block is not None:
            self.on_block(x, t_first)       # must be quick: the speech part should only queue it

    def level_db(self):
        """Mean level of the last ~0.3 s (dBFS)."""
        with self._lock:
            p = np.mean(self._level) if self._level else 0.0
        return 10 * np.log10(p + 1e-12)

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()
