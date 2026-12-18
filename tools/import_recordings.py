"""Turn recordings collected from friends (mp3 / wav / m4a ...) into templates and
training clips: data/templates/<speaker>/<label>_<nn>.wav + .json.

Put the files in data/raw/, named either
    data/raw/<speaker>_<label>.mp3           e.g. amy_six_seven.mp3, amy_sixty.mp3
or  data/raw/<speaker>/<label>.mp3           e.g. data/raw/amy/six_seven.mp3
One file may hold several takes with ~1 s pauses between them; they are split here.
Labels: six_seven (also "67", "sixseven"), sixty, seventy, seven_six, six, seven, talk,
noise (room noise -> data/noise/, used as training noise).

Usage (from final/):
    uv run tools/import_recordings.py --dry-run     # show what would be imported
    uv run tools/import_recordings.py               # import everything in data/raw/
    uv run tools/import_recordings.py --replace     # re-import: delete that speaker's old imports first
Then: uv run tools/label_onsets.py (check the onsets), tools/speech_eval.py, tools/train_kws.py.

Reading: wav / flac / ogg / mp3 through soundfile; anything else (m4a from iPhone voice
memos, aac, ...) through ffmpeg if it is installed."""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                     # noqa: E402
from vad import segments                                # noqa: E402
from speech import estimate_onsets, TEMPLATE_DIR       # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
NOISE_DIR = os.path.join(ROOT, "data", "noise")
EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".mp4", ".webm", ".opus", ".amr")
ALIASES = {"67": "six_seven", "sixseven": "six_seven", "six-seven": "six_seven",
           "six seven": "six_seven", "sevensix": "seven_six", "seven-six": "seven_six",
           "76": "seven_six", "60": "sixty", "70": "seventy", "room": "noise", "silence": "noise",
           "other": "talk"}
LABELS = (C.POS_LABEL,) + tuple(C.NEG_LABELS) + ("noise",)
MERGE_GAP_S = 0.35        # segments closer than this belong to one take ("six" ... "seven")


def parse(path):
    """(speaker, label) from data/raw/<spk>/<label>.ext or data/raw/<spk>_<label>.ext."""
    rel = os.path.relpath(path, RAW).replace("\\", "/")
    stem = re.sub(r"[_ -]\d+$", "", os.path.splitext(rel)[0])   # amy_six_seven_2 -> amy_six_seven
    if re.search(r"[_ -]67$", os.path.splitext(rel)[0]):        # ...but keep amy_67
        stem = os.path.splitext(rel)[0]
    if "/" in stem:
        spk, lab = stem.split("/", 1)
        lab = lab.split("/")[-1]
    else:
        lab = next((l for l in sorted(set(LABELS) | set(ALIASES), key=len, reverse=True)
                    if stem.lower().endswith("_" + l)), None)
        if lab is None:
            return None, None
        spk = stem[:-(len(lab) + 1)]
    lab = lab.lower().strip()
    lab = ALIASES.get(lab, lab)
    lab = lab.rstrip("0123456789_ -") or lab          # six_seven_2 -> six_seven
    lab = ALIASES.get(lab, lab)
    return spk.strip().lower().replace(" ", "_"), (lab if lab in LABELS else None)


def load(path):
    """Mono float audio at AUDIO_FS from any file soundfile or ffmpeg can read."""
    try:
        x, fs = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError("cannot read this format without ffmpeg -> convert it to mp3 or wav")
        with tempfile.TemporaryDirectory() as d:
            tmp = os.path.join(d, "a.wav")
            subprocess.run([ff, "-loglevel", "error", "-y", "-i", path, "-ac", "1",
                            "-ar", str(C.AUDIO_FS), tmp], check=True)
            x, fs = sf.read(tmp, dtype="float32", always_2d=True)
    x = x.mean(axis=1).astype(float)
    if fs != C.AUDIO_FS:
        g = np.gcd(int(fs), C.AUDIO_FS)
        x = resample_poly(x, C.AUDIO_FS // g, int(fs) // g)
    return x


def split_takes(x, fs=C.AUDIO_FS):
    """Cut a file into takes with the VAD. The VAD learns the noise floor from its first
    second, so we put 1 s of a typical pause (100 ms at the 20th energy percentile) in
    front (friends rarely start with silence). Segments closer than MERGE_GAP_S are joined (a pause inside a take)."""
    hop = int(0.1 * fs)
    n = len(x) // hop
    if n < 2:
        return []
    fr = x[:n * hop].reshape(n, hop)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    real = np.where(e > C.VAD_FLOOR_MIN_DB)[0]          # skip digital silence (noise gates)
    if len(real):          # a typical pause frame: 20th percentile (takes fill < 80 % of a file)
        k = real[np.argmin(np.abs(e[real] - np.percentile(e[real], 20)))]
    else:
        k = int(np.argmin(e))
    q = fr[k]
    lead = np.tile(q, fs // hop)
    segs = [(a - len(lead), b - len(lead)) for a, b in segments(np.concatenate([lead, x]), fs)
            if b > len(lead)]
    segs = [(max(a, 0), min(b, len(x))) for a, b in segs]
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] < MERGE_GAP_S * fs:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [x[a:b] for a, b in merged if (b - a) >= C.SEG_MIN_S * fs]


def next_index(folder, label):
    nums = [int(os.path.basename(h)[len(label) + 1:-4]) for h in
            glob.glob(os.path.join(folder, f"{label}_*.wav"))
            if os.path.basename(h)[len(label) + 1:-4].isdigit()]
    return max(nums, default=0) + 1


def main():
    global RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=None, help="default data/raw/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replace", action="store_true",
                    help="delete earlier imports of the same speakers first (recordings made "
                         "with record_templates.py are kept)")
    args = ap.parse_args()
    RAW = os.path.abspath(args.folder or RAW)
    files = sorted(f for f in glob.glob(os.path.join(RAW, "**", "*"), recursive=True)
                   if f.lower().endswith(EXTS))
    if not files:
        sys.exit(f"no audio files in {RAW}")

    plan = []
    for f in files:
        spk, lab = parse(f)
        if lab is None:
            print(f"  skip {os.path.relpath(f, RAW)}: unknown label (use <speaker>_<label>, "
                  f"label one of {', '.join(LABELS)})")
            continue
        plan.append((f, spk, lab))
    if args.replace and not args.dry_run:
        for spk in sorted({s for _, s, _ in plan}):
            for jf in glob.glob(os.path.join(TEMPLATE_DIR, spk, "*.json")):
                if json.load(open(jf)).get("source", "").startswith("import:"):
                    os.remove(jf)
                    if os.path.exists(jf[:-5] + ".wav"):
                        os.remove(jf[:-5] + ".wav")

    table = {}
    for f, spk, lab in plan:
        rel = os.path.relpath(f, RAW)
        try:
            x = load(f)
        except Exception as e:
            print(f"  FAIL {rel}: {e}")
            continue
        peak = 20 * np.log10(np.abs(x).max() + 1e-9)
        if lab == "noise":
            print(f"  {rel}: room noise {len(x) / C.AUDIO_FS:.1f} s")
            if not args.dry_run:
                os.makedirs(NOISE_DIR, exist_ok=True)
                sf.write(os.path.join(NOISE_DIR, f"room_{spk}_{next_index(NOISE_DIR, 'room_' + spk):02d}.wav"),
                         x, C.AUDIO_FS, subtype="FLOAT")
            continue
        if peak > 20 * np.log10(0.0005):
            x = x * min(0.5 / (np.abs(x).max() + 1e-9), 100)   # normalise the peak to -6 dBFS
        takes = split_takes(x)
        long = sum(len(t) / C.AUDIO_FS > C.SEG_MAX_S for t in takes)
        print(f"  {rel}: {spk} / {lab}: {len(takes)} takes"
              f"{f', {long} longer than {C.SEG_MAX_S} s (check)' if long else ''}"
              f"{'  WARNING: very quiet file' if peak < -40 else ''}")
        table[(spk, lab)] = table.get((spk, lab), 0) + len(takes)
        if args.dry_run:
            continue
        folder = os.path.join(TEMPLATE_DIR, spk)
        os.makedirs(folder, exist_ok=True)
        for t in takes:
            i = next_index(folder, lab)
            base = os.path.join(folder, f"{lab}_{i:02d}")
            sf.write(base + ".wav", t.astype(np.float32), C.AUDIO_FS, subtype="FLOAT")
            meta = dict(label=lab, speaker=spk, source=f"import:{rel}",
                        duration=len(t) / C.AUDIO_FS,
                        level_db=float(20 * np.log10(np.sqrt(np.mean(t ** 2)) + 1e-9)))
            if lab == C.POS_LABEL:
                t6, t7 = estimate_onsets(t)
                meta.update(t_six=t6, t_seven=None if np.isnan(t7) else t7, onsets="auto")
            with open(base + ".json", "w") as fj:
                json.dump(meta, fj, indent=2)

    spks = sorted({s for s, _ in table})
    labs = [l for l in LABELS if any(k[1] == l for k in table)]
    print("\ntakes per speaker and label" + (" (dry run, nothing written)" if args.dry_run else ""))
    print(f"{'':12s}" + "".join(f"{l:>11s}" for l in labs))
    for s in spks:
        print(f"{s:12s}" + "".join(f"{table.get((s, l), 0):11d}" for l in labs))
    if not args.dry_run:
        print(f"\nsaved to {os.path.relpath(TEMPLATE_DIR, ROOT)}/<speaker>/\n"
              f"next: uv run tools/label_onsets.py   (onsets are only a guess)")


if __name__ == "__main__":
    main()
