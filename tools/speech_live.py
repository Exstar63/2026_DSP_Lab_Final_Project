"""Live test of the speech side (Saturday MVP item): microphone -> VAD -> MFCC -> KWS or DTW,
prints every speech segment with its distance (kws: 1 - phrase score) and whether it counts as "six seven".

Usage (from final/):
    uv run tools/speech_live.py                  # default mic (config.MIC_PREFER)
    uv run tools/speech_live.py --method dtw --threshold 3.2   # template matching instead
    uv run tools/speech_live.py --mic "Microphone Array"
Stay quiet for the first second (noise floor). Ctrl+C to stop."""
import argparse, os, sys, time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                   # noqa: E402
from audio_stream import AudioStream                 # noqa: E402
from speech import Recognizer, SpeechWorker, make_recognizer   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", default=None)
    ap.add_argument("--method", default=C.SPEECH_METHOD, choices=["kws", "dtw"])
    ap.add_argument("--threshold", type=float, default=None,
                    help="DTW distance threshold (dtw) or word posterior (kws)")
    args = ap.parse_args()

    rec = make_recognizer(args.method)
    if args.threshold is not None:
        rec.threshold = args.threshold
        if hasattr(rec, "word_th"):
            rec.word_th = args.threshold
    if rec.n_pos == 0:
        sys.exit("no six_seven templates -> run tools/record_templates.py first")
    stream = AudioStream(args.mic).start()
    worker = SpeechWorker(stream, rec)
    worker.start()
    print(f"mic {stream.mic_name}, {len(rec.templates)} templates ({rec.n_pos} six_seven), "
          f"threshold {rec.threshold}\nquiet for 1 s (noise floor)... then speak. Ctrl+C = stop")
    t_start = time.perf_counter()
    hits = 0
    try:
        while True:
            time.sleep(0.05)
            for e in worker.get_events():
                now = time.perf_counter()
                hits += e.hit
                six = f"{e.t_six - t_start:5.2f}" if np.isfinite(e.t_six) else "  -  "
                sev = f"{e.t_seven - t_start:5.2f}" if np.isfinite(e.t_seven) else "  -  "
                print(f"[{e.t0 - t_start:6.2f}-{e.t1 - t_start:6.2f} s] dist {e.dist:5.2f} "
                      f"(neg {e.dist_neg:5.2f})  {'>>> SIX SEVEN <<<' if e.hit else '    no         '}"
                      f"  six {six} seven {sev}  {e.level_db:5.1f} dB  "
                      f"lag {1000 * (now - e.t1):4.0f} ms  [{e.best}]  hits {hits}")
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        stream.stop()


if __name__ == "__main__":
    main()
