"""Plot a recorded session: wrist heights (raw + zero-phase band-pass), sliding
corr(yL, yR), waving frequency and the audio spectrogram on one time axis.

Usage: uv run tools/plot_session.py [folder] [--tracker pose] [--compare hands]
    folder     data/sessions/<folder>  (default: newest session)
    --tracker  which track_<tracker>.csv to plot (default pose)
    --compare  also draw the corr curve of another tracker (e.g. hands, pose_raw)
Saves plot_<tracker>.png in the session folder."""
import argparse, glob, json, os, sys

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                  # noqa: E402
import motion as M                                  # noqa: E402
from tracks import read_csv                         # noqa: E402

UNITS = {"pose": "shoulder widths", "pose_raw": "shoulder widths", "hands": "palm sizes"}


def video_shift(folder):
    """Sessions recorded before the webcam-delay correction get it applied here."""
    meta = json.load(open(os.path.join(folder, "meta.json")))
    return C.VIDEO_LATENCY_S - meta.get("video_latency_applied", 0.0)


def load_track(folder, name):
    """track_<name>.csv; old sessions only have hands.csv (palmL/palmR columns).
    Returns (t, yL, yR, scale) with t on the audio clock (webcam delay removed)."""
    f = os.path.join(folder, f"track_{name}.csv")
    sh = video_shift(folder)
    if os.path.exists(f):
        d = read_csv(f)
        return d["t"] - sh, d["yL"], d["yR"], np.nanmedian(d["scale"])
    if name == "hands" and os.path.exists(os.path.join(folder, "hands.csv")):
        d = np.genfromtxt(os.path.join(folder, "hands.csv"), delimiter=",", names=True)
        return d["t"] - sh, d["yL"], d["yR"], np.nanmedian(np.r_[d["palmL"], d["palmR"]])
    sys.exit(f"no track_{name}.csv in {folder} -> run tools/track_offline.py {folder} --tracker {name}")


def analyse(t, yL, yR, scale):
    """Resample both sides on one uniform grid, band-pass, sliding corr."""
    tu, a = M.resample_uniform(t, yL / scale)
    _, b = M.resample_uniform(t, yR / scale, t0=tu[0], t1=tu[-1] + 0.5 / C.MOTION_FS)
    b = b[:len(a)]
    af, bf = M.bandpass_zero_phase(a), M.bandpass_zero_phase(b)
    tc, cc = M.sliding_corr(tu, af, bf)
    return tu, a, b, af, bf, tc, cc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--tracker", default="pose")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    folder = args.folder
    if folder is None:
        cand = sorted(glob.glob(os.path.join(ROOT, "data", "sessions", "*")), key=os.path.getmtime)
        if not cand:
            sys.exit("no sessions found")
        folder = cand[-1]
    meta = json.load(open(os.path.join(folder, "meta.json")))

    t, yL, yR, scale = load_track(folder, args.tracker)
    both = np.mean(~np.isnan(yL) & ~np.isnan(yR))
    tu, a, b, af, bf, tc, cc = analyse(t, yL, yR, scale)
    f0, sharp = M.dominant_freq(af - bf)                 # difference signal = the 67 component
    unit = UNITS.get(args.tracker, "scale units")

    audio, fs = sf.read(os.path.join(folder, "audio.wav"))
    ta0 = meta["t_audio0"]

    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1, 0.7, 1.2]))
    ax[0].plot(tu, a - np.mean(a), label="left")
    ax[0].plot(tu, b - np.mean(b), label="right")
    ax[0].set_ylabel(f"height ({unit})")
    ax[0].set_title(f"{os.path.basename(folder)} [{args.tracker}]: raw wrist heights (mean removed), "
                    f"{meta['fps_measured']:.1f} fps, both found {100 * both:.0f} %")
    ax[0].legend(loc="upper right")
    ax[1].plot(tu, af, label="left")
    ax[1].plot(tu, bf, label="right")
    ax[1].set_ylabel(f"height ({unit})")
    ax[1].set_title(f"zero-phase band-pass {C.BP_LOW_HZ}-{C.BP_HIGH_HZ} Hz   "
                    f"(waving f0 = {f0:.2f} Hz = {60 * f0:.0f} BPM, peak/mean {sharp:.1f})")
    ax[1].legend(loc="upper right")
    ax[2].plot(tc, cc, "k.-", label=args.tracker)
    if args.compare:
        r = analyse(*load_track(folder, args.compare))
        ax[2].plot(r[5], r[6], ".-", color="gray", alpha=0.7, label=args.compare)
    ax[2].axhline(C.CORR_PASS, color="r", ls="--", label=f"pass < {C.CORR_PASS}")
    ax[2].set_ylim(-1.05, 1.05)
    ax[2].set_ylabel("corr(yL, yR)")
    ax[2].set_title(f"sliding correlation ({C.MOTION_WIN_S:.0f} s window, {C.MOTION_HOP_S} s hop)")
    ax[2].legend(loc="upper right")
    ax[3].specgram(audio + 1e-9, NFFT=512, Fs=fs, noverlap=352,
                   xextent=(ta0, ta0 + len(audio) / fs), cmap="magma", vmin=-140, vmax=-20)
    ax[3].set_ylim(0, 8000)
    ax[3].set_ylabel("frequency (Hz)")
    ax[3].set_xlabel("time (s)")
    ax[3].set_title(f"microphone spectrogram (512-pt Hann, 10 ms hop, fixed -140..-20 dB scale), "
                    f"peak {20 * np.log10(np.abs(audio).max() + 1e-9):.0f} dBFS")
    fig.tight_layout()
    out = os.path.join(folder, f"plot_{args.tracker}.png")
    fig.savefig(out, dpi=110)
    print(f"saved {out}\n  both found {100 * both:.0f} %, f0 {f0:.2f} Hz, "
          f"median corr {np.median(cc):+.2f}, windows passing {100 * np.mean(cc < C.CORR_PASS):.0f} %")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
