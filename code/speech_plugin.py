"""Adapter: plugs the speech part (speech.py: SpeechWorker + Recognizer) into the app.

The app owns the microphone (audio_io.AudioInput live, or the recorded audio.wav in
replay) and calls feed(block, t_first) for every 20 ms block. SpeechWorker expects a
stream object with read_new(), so FeedStream provides exactly that from the fed
blocks; the worker thread then runs VAD -> MFCC -> DTW as usual and poll() hands the
finished SpeechEvents to the fusion. speech.py itself is used unchanged."""
import threading

import numpy as np

import config as C


class FeedStream:
    """Minimal stand-in for audio_stream.AudioStream, filled by feed()."""

    def __init__(self, fs=C.AUDIO_FS):
        self.fs = fs
        self.lock = threading.Lock()
        self.pending = []                     # (samples, t_first) not yet read

    def feed(self, x, t_first):
        with self.lock:
            self.pending.append((np.asarray(x, np.float32), float(t_first)))

    def read_new(self):
        """(samples, time of the first one) of everything fed since the last call."""
        with self.lock:
            blocks, self.pending = self.pending, []
        if not blocks:
            return np.zeros(0, np.float32), None
        return np.concatenate([b[0] for b in blocks]), blocks[0][1]


class SpeechDetector:
    """The app's speech plug-in interface (build_plan.md section 10)."""

    def __init__(self, fs=C.AUDIO_FS):
        import speech                         # the speech part (teammate)
        self.stream = FeedStream(fs)
        # config.SPEECH_METHOD: "kws" classifier (models/kws.joblib), falls back to DTW
        rec = speech.make_recognizer()
        if isinstance(rec, speech.Recognizer):                       # DTW templates
            if rec.n_pos == 0:
                raise RuntimeError("no KWS model (models/kws.joblib) and no 'six_seven' "
                                   "templates in data/templates")
            print(f"speech: DTW, {rec.n_pos} six_seven templates, threshold {rec.threshold}")
        else:
            print(f"speech: {type(rec).__name__}, word threshold {rec.threshold}")
        from kws import KWSRecognizer
        if isinstance(rec, KWSRecognizer) and C.KWS_STREAM:
            # classifier on the stream, no VAD gate (kws_stream.py): robust in a loud room
            from kws_stream import KWSStreamWorker
            self.worker = KWSStreamWorker(self.stream, rec.m)
            print("speech: streaming KWS (no VAD gate)")
        else:
            self.worker = speech.SpeechWorker(self.stream, rec)
        self.worker.start()

    def feed(self, x, t_first):               # audio callback: only queues
        self.stream.feed(x, t_first)

    def poll(self):
        return self.worker.get_events()

    def record_templates(self):
        """Key 't': re-read data/templates (after re-recording them on site)."""
        n = self.worker.reload_templates()
        print(f"speech: reloaded recogniser ({n} six_seven templates / KWS model)")

    def close(self):
        self.worker.stop()
