"""Train the "six" / "seven" / other / noise classifier with added noise.

Usage (from final/):
    uv run tools/get_speech_commands.py      # once: data/speech_commands/
    uv run tools/train_kws.py                # -> models/kws.joblib + results/kws_*.png/.txt
    uv run tools/train_kws.py --no-own       # without our own recordings (fair test on them)
    uv run tools/train_kws.py --holdout amy bob   # train without 2 friends, test the phrase on them

Data
  six / seven      : all Speech Commands v0.02 clips of these words, cut to KWS_WIN_S
                     around the word (energy centre)
  other            : KWS_OTHER_PER_WORD clips of each of the other 33 words
                     + our own negatives from data/templates (sixty, seventy, seven six, ...)
  noise            : random 1 s slices of the background-noise recordings
  own six / seven  : cut out of our "six seven" templates at the labelled onsets
                     (only if t_seven is set), repeated OWN_REPEAT times
  Speech Commands' own validation_list / testing_list keep speakers apart.

Noise (the demo room is not quiet): every training clip is used KWS_COPIES times with
a random time shift, a random gain and, with probability KWS_NOISY_PROB, noise at a
random SNR in KWS_SNR_DB; in KWS_CONTEXT_PROB of the copies another word is put right
before or after the word (live, "six" and "seven" share a window). Noise sources: Speech Commands _background_noise_ (white,
pink, tap, dishes, bike, ...) + any of our room recordings in data/noise/*.wav.
Each noise file is split in time: first 80 % for training, last 20 % for testing.

Test: the testing-list speakers at clean / 20 / 10 / 5 / 0 dB SNR -> accuracy table,
confusion matrix at 10 dB, and the phrase detector on our own recordings."""
import argparse, glob, json, os, sys, time

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                         # noqa: E402
from kws import WIN, clip_features, fit_length, trim_active, KWSRecognizer   # noqa: E402

SC = os.path.join(ROOT, "data", "speech_commands")
OWN_REPEAT = 5
TEST_SNRS = (None, 20, 10, 5, 0)          # None = clean


def read(path):
    x, fs = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if fs != C.AUDIO_FS:
        from scipy.signal import resample_poly
        x = resample_poly(x, C.AUDIO_FS, fs)
    return np.asarray(x, float)


# ---------------- data ----------------
def split_lists():
    def rd(name):
        f = os.path.join(SC, name)
        return set(open(f).read().split()) if os.path.exists(f) else None
    return rd("validation_list.txt"), rd("testing_list.txt")


def which_split(rel, val, test):
    if test is not None:
        return "test" if rel in test else "val" if rel in val else "train"
    spk = os.path.basename(rel).split("_")[0]           # fallback: hash of the speaker id
    h = sum(map(ord, spk)) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def load_sc(rng):
    """{split: [(clip, class)]} from Speech Commands."""
    val, test = split_lists()
    data = {"train": [], "val": [], "test": []}
    words = sorted(d for d in os.listdir(SC)
                   if os.path.isdir(os.path.join(SC, d)) and not d.startswith("_"))
    for w in words:
        files = sorted(glob.glob(os.path.join(SC, w, "*.wav")))
        if w in ("six", "seven"):
            cls = w
        else:
            cls = "other"
            rng.shuffle(files)
            files = files[:C.KWS_OTHER_PER_WORD]
        for f in files:
            rel = f"{w}/{os.path.basename(f)}"
            data[which_split(rel, val, test)].append((read(f), cls))
    return data


def load_noise():
    """(train_parts, test_parts): long noise recordings split 80 / 20 in time."""
    files = glob.glob(os.path.join(SC, "_background_noise_", "*.wav")) + \
        glob.glob(os.path.join(ROOT, "data", "noise", "*.wav"))
    tr, te = [], []
    for f in files:
        x = read(f)
        if len(x) < 2 * WIN:
            continue
        k = int(0.8 * len(x))
        tr.append(x[:k])
        te.append(x[k:])
    return tr, te, [os.path.basename(f) for f in files]


def load_own(holdout=()):
    """Our recordings: six / seven cut at the labelled onsets, negatives as "other".
    Speakers in holdout are left out (they are the phrase test set)."""
    out = []
    for jf in sorted(glob.glob(os.path.join(ROOT, "data", "templates", "*", "*.json"))):
        meta = json.load(open(jf))
        wav = jf[:-5] + ".wav"
        if not os.path.exists(wav) or os.path.basename(os.path.dirname(jf)) in holdout:
            continue
        x = read(wav)
        fs = C.AUDIO_FS
        if meta.get("label") == C.POS_LABEL:
            t6, t7 = meta.get("t_six"), meta.get("t_seven")
            if t6 is None or t7 is None:
                continue
            a6, a7 = int(max(t6 - 0.05, 0) * fs), int(max(t7 - 0.05, 0) * fs)
            out.append((x[a6:a7], "six"))
            out.append((x[a7:], "seven"))
        elif meta.get("label") in ("six", "seven"):
            # a lone "six" / "seven" IS that word (the phrase rule in kws_stream rejects
            # it later because the partner word is missing); labelling it "other" taught
            # the model the opposite of Speech Commands (fixed 12/20)
            out.append((x, meta["label"]))
        elif meta.get("label") == "seven_six":
            continue      # both words in one 0.8 s window: no single class fits (DTW only)
        else:
            out.append((x, "other"))      # sixty, seventy, talk, ...
    return out


# ---------------- augmentation ----------------
def noise_slice(parts, n, rng):
    """Random n-sample slice of a random noise part. Parts shorter than n are skipped
    (the 20 % test split of a 3 s room recording is only 0.6 s < 0.8 s window); if
    every part is short, one is tiled to length n."""
    long = [p for p in parts if len(p) > n]
    if not long:
        p = parts[rng.integers(len(parts))]
        return np.resize(p, n)
    p = long[rng.integers(len(long))]
    s = rng.integers(0, len(p) - n)
    return p[s:s + n]


def add_noise(x, parts, snr_db, rng):
    """x + noise scaled to the given SNR (signal power over the whole 1 s clip)."""
    nz = noise_slice(parts, len(x), rng)
    ps, pn = np.mean(x ** 2), np.mean(nz ** 2) + 1e-12
    if ps < 1e-10:                          # (a noise clip: just add it)
        return x + nz
    return x + nz * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))


def with_context(x, pool, rng):
    """Put another word right before or after the centred word, cut at the window
    edge: live, the window on "six" also holds the start of "seven" (and vice versa).
    The label stays the word in the middle."""
    w = trim_active(x)
    nb = trim_active(pool[rng.integers(len(pool))]) * 10 ** (rng.uniform(-6, 6) / 20)
    gap = np.zeros(int(rng.uniform(0.0, 0.12) * C.AUDIO_FS))
    side = rng.random() < 0.5
    y = np.concatenate([w, gap, nb]) if side else np.concatenate([nb, gap, w])
    c = len(w) // 2 if side else len(nb) + len(gap) + len(w) // 2      # centre of the word
    out = np.zeros(WIN)
    s = c - WIN // 2                                                    # window around it
    a, b = max(s, 0), min(s + WIN, len(y))
    out[a - s:b - s] = y[a:b]
    return out


def augment(x, cls, parts, pool, rng):
    if cls != "noise" and pool and rng.random() < C.KWS_CONTEXT_PROB:
        x = with_context(x, pool, rng)
    x = fit_length(x, rng=rng)
    sh = int(rng.uniform(-C.KWS_SHIFT_S, C.KWS_SHIFT_S) * C.AUDIO_FS)
    x = np.roll(x, sh)
    if sh > 0:
        x[:sh] = 0
    elif sh < 0:
        x[sh:] = 0
    x = x * 10 ** (rng.uniform(-C.KWS_GAIN_DB, C.KWS_GAIN_DB) / 20)
    if rng.random() < C.KWS_NOISY_PROB:
        x = add_noise(x, parts, rng.uniform(*C.KWS_SNR_DB), rng)
    return x


def noise_clips(parts, n, rng):
    """Examples of the "noise" class: noise slices at random levels (+ a few near-silent)."""
    out = []
    for _ in range(n):
        g = 10 ** (rng.uniform(-40, 0) / 20) if rng.random() > 0.1 else 1e-3
        out.append((noise_slice(parts, WIN, rng) * g, "noise"))
    return out


def featurize(items, rng, parts=None, copies=1, snr=None, pool=None):
    X, y = [], []
    for x, cls in items:
        for _ in range(copies):
            if parts is not None and snr == "aug":
                z = augment(x, cls, parts, pool, rng)
            else:
                z = fit_length(x)
                if snr is not None and cls != "noise":
                    z = add_noise(z, parts, snr, rng)
            X.append(clip_features(z))
            y.append(cls)
    return np.array(X, dtype=np.float32), np.array(y)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-own", action="store_true", help="do not train on data/templates")
    ap.add_argument("--holdout", nargs="+", default=[],
                    help="speakers (folder names in data/templates) kept out of training; "
                         "the phrase test then runs only on them -> honest numbers")
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if not os.path.isdir(os.path.join(SC, "six")):
        sys.exit("data/speech_commands missing -> uv run tools/get_speech_commands.py")
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix
    import joblib
    rng = np.random.default_rng(args.seed)
    t_start = time.time()

    print("loading Speech Commands ...")
    sc = load_sc(rng)
    n_tr, n_te, names = load_noise()
    print(f"  noise files: {', '.join(names)}")
    own = [] if args.no_own else load_own(set(args.holdout))
    for k, v in sc.items():
        cnt = {c: sum(1 for _, cc in v if cc == c) for c in ("six", "seven", "other")}
        print(f"  {k:5s} {cnt}")
    print(f"  own clips: {len(own)} (x{OWN_REPEAT})")

    n_noise = int(np.mean([sum(1 for _, c in sc['train'] if c == w) for w in ("six", "seven")]))
    train = sc["train"] + own * OWN_REPEAT + noise_clips(n_tr, n_noise, rng)
    val = sc["val"] + noise_clips(n_tr, n_noise // 8, rng)
    test = sc["test"] + noise_clips(n_te, n_noise // 8, rng)

    print(f"features ({len(train)} x {C.KWS_COPIES} augmented copies) ...")
    pool = [x for x, c in train if c != "noise"]          # neighbour words for context
    Xtr, ytr = featurize(train, rng, n_tr, copies=C.KWS_COPIES, snr="aug", pool=pool)
    Xva, yva = featurize(val, rng, n_tr, snr="aug", pool=pool)
    scaler = StandardScaler().fit(Xtr)
    print(f"training MLP {args.hidden} on {Xtr.shape} ...")
    model = MLPClassifier(hidden_layer_sizes=tuple(args.hidden), alpha=1e-3, batch_size=256,
                          learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=6, random_state=args.seed)
    model.fit(scaler.transform(Xtr), ytr)
    va_acc = model.score(scaler.transform(Xva), yva)
    print(f"  {model.n_iter_} epochs, validation accuracy (augmented) {va_acc:.3f}")

    # ---- test at fixed SNRs ----
    classes = [str(c) for c in model.classes_]
    lines = [f"KWS test (Speech Commands testing_list speakers, noise from held-out 20 %)",
             f"classes {classes}, hidden {args.hidden}, own clips {len(own)}"]
    acc_snr, cm10 = [], None
    for snr in TEST_SNRS:
        Xte, yte = featurize(test, np.random.default_rng(1), n_te, snr=snr)
        pred = model.predict(scaler.transform(Xte))
        acc = float(np.mean(pred == yte))
        per = {c: float(np.mean(pred[yte == c] == c)) for c in classes}
        acc_snr.append((snr, acc, per))
        lab = "clean" if snr is None else f"{snr:2d} dB"
        lines.append(f"  {lab:6s} acc {acc:.3f}  " + "  ".join(f"{c} {per[c]:.2f}" for c in classes))
        if snr == 10:
            cm10 = confusion_matrix(yte, pred, labels=classes)
    lines.append("confusion at 10 dB (rows = true, cols = predicted): " + " ".join(classes))
    lines += ["  " + " ".join(f"{v:5d}" for v in row) + f"   {classes[i]}" for i, row in enumerate(cm10)]

    # ---- save the model ----
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    bundle = dict(model=model, scaler=scaler, classes=classes, win_s=C.KWS_WIN_S,
                  info=dict(hidden=args.hidden, own=len(own), val_acc=va_acc,
                            test=[(s, a) for s, a, _ in acc_snr],
                            snr_range=C.KWS_SNR_DB, trained=time.strftime("%Y-%m-%d %H:%M")))
    path = os.path.join(ROOT, C.KWS_MODEL)
    joblib.dump(bundle, path, compress=3)
    lines.append(f"saved {os.path.relpath(path, ROOT)} ({os.path.getsize(path) / 1e6:.1f} MB)")

    # ---- phrase detector on our own recordings (biased if they were trained on) ----
    temps = sorted(glob.glob(os.path.join(ROOT, "data", "templates", "*", "*.wav")))
    if args.holdout:
        temps = [w for w in temps if os.path.basename(os.path.dirname(w)) in args.holdout]
    if temps:
        rec = KWSRecognizer(bundle)
        res = {}
        for snr in (None, 10):
            for w in temps:
                lab = os.path.basename(w).rsplit("_", 1)[0]
                x = read(w)
                pad = np.zeros(int(0.3 * C.AUDIO_FS))
                x = np.concatenate([pad, x, pad])
                if snr is not None:
                    x = add_noise(x, n_te, snr, np.random.default_rng(2))
                ev = rec.recognize(x, 0.0, C.AUDIO_FS, seg=(0.3, len(x) / C.AUDIO_FS - 0.3))
                res.setdefault((lab, snr), []).append(ev.hit)
        note = (f"  (held-out speakers {args.holdout})" if args.holdout else
                "" if args.no_own else "  (these clips were also in the training set -> optimistic)")
        lines.append(f"phrase detector on data/templates{note}:")
        for (lab, snr), h in sorted(res.items(), key=lambda k: (k[0][0] != C.POS_LABEL, k[0][0], -1 if k[0][1] is None else k[0][1])):
            lines.append(f"  {lab:10s} {'clean' if snr is None else f'{snr} dB':6s} "
                         f"{'hit' if lab == C.POS_LABEL else 'false hit'} rate {np.mean(h):.2f} (n={len(h)})")
    lines.append(f"total time {time.time() - t_start:.0f} s")
    print("\n".join(lines))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", "kws_metrics.txt"), "w").write("\n".join(lines) + "\n")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.arange(len(TEST_SNRS))
    for c in classes:
        ax[0].plot(xs, [p[c] for _, _, p in acc_snr], "o-", label=c)
    ax[0].plot(xs, [a for _, a, _ in acc_snr], "k--", label="all")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(["clean" if s is None else f"{s} dB" for s in TEST_SNRS])
    ax[0].set_ylim(0, 1.02)
    ax[0].set_xlabel("test SNR")
    ax[0].set_ylabel("accuracy (recall per class)")
    ax[0].legend()
    cmn = cm10 / cm10.sum(1, keepdims=True)
    ax[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax[1].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                       color="w" if cmn[i, j] > 0.5 else "k")
    ax[1].set_xticks(range(len(classes)))
    ax[1].set_xticklabels(classes)
    ax[1].set_yticks(range(len(classes)))
    ax[1].set_yticklabels(classes)
    ax[1].set_xlabel("predicted")
    ax[1].set_ylabel("true")
    ax[1].set_title("confusion at 10 dB SNR")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "kws_test.png"), dpi=110)
    print("saved results/kws_metrics.txt, results/kws_test.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
