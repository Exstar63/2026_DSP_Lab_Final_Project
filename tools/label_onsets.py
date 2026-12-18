"""Mark the onsets of "six" and "seven" in each six_seven template by hand (S2).

Usage (from final/):
    uv run tools/label_onsets.py                 # templates whose onsets are still "auto"
    uv run tools/label_onsets.py --all           # every six_seven template
    uv run tools/label_onsets.py --speaker nicky

For each template a window shows the waveform, spectrogram and ZCR with the current
onsets (dashed). Click twice: first the start of "six", then the start of "seven"
(look for the start of the /s/ hiss at 4-8 kHz; for "seven" it is where the /ks/
of "six" turns into the /s/ before the "e" vowel). Press Enter without clicking to
keep the current marks. The window plays the template once when it opens (--no-play
to turn off). Saved into the template's .json with "onsets": "hand"."""
import argparse, glob, json, os, sys

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                    # noqa: E402
from speech import TEMPLATE_DIR                       # noqa: E402
from vad import frame_features                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also templates already labelled by hand")
    ap.add_argument("--speaker", default="*")
    ap.add_argument("--no-play", action="store_true")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(TEMPLATE_DIR, args.speaker, f"{C.POS_LABEL}_*.json")))
    todo = [f for f in files if args.all or json.load(open(f)).get("onsets") != "hand"]
    print(f"{len(todo)} of {len(files)} templates to label")
    for k, jf in enumerate(todo):
        meta = json.load(open(jf))
        x, fs = sf.read(jf[:-5] + ".wav")
        t = np.arange(len(x)) / fs
        hop = int(C.FRAME_HOP_S * fs)
        e_db, zcr = frame_features(x, hop)
        tf = (np.arange(len(zcr)) + 0.5) * hop / fs

        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True,
                               gridspec_kw=dict(height_ratios=[1, 1.6, 0.8]))
        ax[0].plot(t, x, lw=0.5)
        ax[0].set_title(f"[{k + 1}/{len(todo)}] {os.path.relpath(jf, TEMPLATE_DIR)}: "
                        f"click 'six' then 'seven' (Enter = keep)")
        ax[1].specgram(x + 1e-9, NFFT=256, Fs=fs, noverlap=224, cmap="magma")
        ax[1].set_ylim(0, fs / 2)
        ax[1].set_ylabel("Hz")
        ax[2].plot(tf, zcr, "k", label="ZCR")
        ax[2].axhline(C.VAD_ZCR_MIN, color="gray", ls=":")
        ax2 = ax[2].twinx()
        ax2.plot(tf, e_db, "tab:orange", lw=0.8)
        ax2.set_ylabel("dB", color="tab:orange")
        ax[2].set_ylabel("ZCR")
        ax[2].set_xlabel("time (s)")
        for key, col in (("t_six", "tab:green"), ("t_seven", "tab:blue")):
            if meta.get(key) is not None:
                for a in ax:
                    a.axvline(meta[key], color=col, ls="--")
        fig.tight_layout()
        plt.show(block=False)
        if not args.no_play:
            try:
                import sounddevice as sd
                sd.play(x, fs)
            except Exception:
                pass
        pts = plt.ginput(2, timeout=0)
        plt.close(fig)
        if len(pts) == 2:
            t6, t7 = sorted(p[0] for p in pts)
            meta.update(t_six=float(t6), t_seven=float(t7), onsets="hand")
            print(f"  {os.path.basename(jf)}: six {t6:.3f} s, seven {t7:.3f} s")
        elif len(pts) == 0 and meta.get("t_six") is not None and meta.get("t_seven") is not None:
            meta["onsets"] = "hand"          # auto marks confirmed
            print(f"  {os.path.basename(jf)}: kept")
        else:
            print(f"  {os.path.basename(jf)}: skipped (need two clicks)")
            continue
        with open(jf, "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
