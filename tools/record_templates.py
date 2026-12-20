"""Record "six seven" templates and negative words for the DTW recogniser (S1).

Usage (from final/):
    uv run tools/record_templates.py --speaker nicky                 # 5 x six_seven + 2 x each negative
    uv run tools/record_templates.py --speaker yuqi --takes 5 --neg-takes 3
    uv run tools/record_templates.py --speaker nicky --labels six_seven --takes 3   # only add more positives
    uv run tools/record_templates.py --speaker demo --noise-only --noise-s 30   # room noise only
    uv run tools/record_templates.py --list-devices

The room noise recorded first is also saved to data/noise/ (extra training noise for
tools/train_kws.py). Each take is RECORD_S seconds; the VAD trims it to the spoken part. Saved to
data/templates/<speaker>/<label>_<nn>.wav (+ .json with the automatic onset guess;
fix the onsets with tools/label_onsets.py). Existing files are never overwritten."""
import argparse, glob, json, os, sys

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                       # noqa: E402
from devices import resolve_mic, list_devices            # noqa: E402
from vad import segments                                  # noqa: E402
from speech import estimate_onsets, TEMPLATE_DIR         # noqa: E402

RECORD_S = 2.5
PROMPTS = {
    "six_seven": 'say "SIX SEVEN" (like in the meme)',
    "sixty": 'say "SIXTY"',
    "seventy": 'say "SEVENTY"',
    "seven_six": 'say "SEVEN SIX"',
    "six": 'say only "SIX"',
    "seven": 'say only "SEVEN"',
    "talk": "say any short phrase (e.g. 'hello there', 'nice to meet you')",
}


def record(seconds, mic):
    x = sd.rec(int(seconds * C.AUDIO_FS), samplerate=C.AUDIO_FS, channels=1,
               dtype="float32", device=mic)
    sd.wait()
    return x[:, 0]


TRIM_PRE_S = 0.12    # audio kept before the first VAD frame
TRIM_POST_S = 0.35   # ... and after the last one: the "-ven" of "seven" (/v/ + nasal) is
                     # ~10 dB quieter than "six" and falls below the VAD threshold, so a
                     # tight VAD cut kept only "six se-" (12/20, Kyle's w300 takes)


def trim(take, noise):
    """VAD needs the noise floor first: run it on noise + take, keep the span from the
    first to the last segment (a pause between "six" and "seven" may split it), plus
    TRIM_PRE_S / TRIM_POST_S of margin so quiet word endings are not cut."""
    sig = np.concatenate([noise, take])
    segs = [(max(a - len(noise), 0), b - len(noise)) for a, b in segments(sig) if b > len(noise)]
    if not segs:
        return None
    s0 = max(segs[0][0] - int(TRIM_PRE_S * C.AUDIO_FS), 0)
    s1 = min(segs[-1][1] + int(TRIM_POST_S * C.AUDIO_FS), len(take))
    if s1 >= len(take) - int(0.02 * C.AUDIO_FS):
        print("  WARNING: speech runs to the end of the recording -> start speaking earlier")
    return take[s0:s1]


def next_index(folder, label):
    have = glob.glob(os.path.join(folder, f"{label}_*.wav"))
    nums = [int(os.path.basename(h)[len(label) + 1:-4]) for h in have
            if os.path.basename(h)[len(label) + 1:-4].isdigit()]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", help="name of the person speaking (folder name)")
    ap.add_argument("--takes", type=int, default=5, help="takes of six_seven")
    ap.add_argument("--neg-takes", type=int, default=2, help="takes of each negative word")
    ap.add_argument("--labels", nargs="+", default=[C.POS_LABEL] + list(C.NEG_LABELS))
    ap.add_argument("--mic", default=None, help="mic index or name part (default: config.MIC_PREFER)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--noise-s", type=float, default=3.0, help="room-noise recording length (s)")
    ap.add_argument("--noise-only", action="store_true",
                    help="only record room noise (e.g. 30 s in the demo room) to data/noise/")
    args = ap.parse_args()
    if args.list_devices:
        list_devices()
        return
    if not args.speaker:
        sys.exit("give --speaker <name>")

    mic, mic_name = resolve_mic(args.mic)
    folder = os.path.join(TEMPLATE_DIR, args.speaker)
    os.makedirs(folder, exist_ok=True)
    print(f"mic: {mic_name}\nsaving to {folder}")

    input(f"\nFirst {args.noise_s:.0f} s of room noise: stay QUIET, press Enter...")
    noise = record(args.noise_s, mic)
    noise_db = 20 * np.log10(np.sqrt(np.mean(noise ** 2)) + 1e-9)
    print(f"  noise level {noise_db:.1f} dBFS")
    nd = os.path.join(ROOT, "data", "noise")          # room noise -> KWS training noise
    os.makedirs(nd, exist_ok=True)
    sf.write(os.path.join(nd, f"room_{args.speaker}_{next_index(nd, 'room_' + args.speaker):02d}.wav"),
             noise, C.AUDIO_FS, subtype="FLOAT")
    if args.noise_only:
        print(f"  saved room noise to {os.path.relpath(nd, ROOT)} (used by tools/train_kws.py)")
        return
    if noise_db < -90:
        print("  WARNING: the mic gives silence -> wrong mic? use --list-devices / --mic")

    for label in args.labels:
        n_takes = args.takes if label == C.POS_LABEL else args.neg_takes
        k = 0
        while k < n_takes:
            cmd = input(f"\n[{label} {k + 1}/{n_takes}] {PROMPTS.get(label, label)} "
                        f"-> Enter, speak within {RECORD_S:.1f} s (s = skip label, q = quit): ").strip()
            if cmd == "q":
                return
            if cmd == "s":
                break
            take = record(RECORD_S, mic)
            seg = trim(take, noise)
            if seg is None:
                print("  no speech found (too quiet?) -> again")
                continue
            lvl = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
            print(f"  kept {len(seg) / C.AUDIO_FS:.2f} s, level {lvl:.1f} dBFS")
            if len(seg) / C.AUDIO_FS > C.SEG_MAX_S:
                print(f"  note: longer than SEG_MAX_S = {C.SEG_MAX_S} s, live it would be split")
            ans = input("  Enter = keep, r = redo, p = play: ").strip()
            while ans == "p":
                sd.play(seg, C.AUDIO_FS)
                sd.wait()
                ans = input("  Enter = keep, r = redo, p = play: ").strip()
            if ans == "r":
                continue
            i = next_index(folder, label)
            base = os.path.join(folder, f"{label}_{i:02d}")
            sf.write(base + ".wav", seg, C.AUDIO_FS, subtype="FLOAT")
            meta = dict(label=label, speaker=args.speaker, mic=mic_name,
                        duration=len(seg) / C.AUDIO_FS, level_db=float(lvl))
            if label == C.POS_LABEL:
                t6, t7 = estimate_onsets(seg)
                meta.update(t_six=t6, t_seven=None if np.isnan(t7) else t7, onsets="auto")
                print(f"  onset guess: six {t6:.2f} s, seven "
                      f"{'?' if np.isnan(t7) else f'{t7:.2f} s'} (check with label_onsets.py)")
            with open(base + ".json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"  saved {os.path.relpath(base, ROOT)}.wav")
            k += 1
    print("\ndone. next: uv run tools/label_onsets.py   then   uv run tools/speech_eval.py")


if __name__ == "__main__":
    main()
