"""Choose the DTW threshold (S7) and check the recogniser offline.

Usage (from final/):
    uv run tools/speech_eval.py                       # leave-one-out on data/templates -> threshold
    uv run tools/speech_eval.py --cross-speaker       # each take only vs the OTHER speakers' templates
    uv run tools/speech_eval.py --no-cmvn             # same without CMVN (report experiment 2)
    uv run tools/speech_eval.py --session data/sessions/good67_...   # events in a recording
    uv run tools/speech_eval.py --session <folder> --method dtw      # same with DTW templates

Leave-one-out: every template recording is treated as a test utterance and matched
against all the other templates (never itself). "six_seven" takes are the positives,
all other labels the negatives. We sweep the threshold, plot the ROC, and suggest the
threshold with the largest TPR - FPR. Put the number into config.DTW_THRESHOLD.
Results go to results/speech_eval_<mode>.png / .csv."""
import argparse, csv, json, os, sys

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                                         # noqa: E402
import speech as S                                         # noqa: E402


def leave_one_out(cross_speaker):
    temps = S.load_templates()
    if not temps:
        sys.exit("no templates in data/templates -> run tools/record_templates.py first")
    rows = []
    for t in temps:
        others = [u for u in temps if u.name != t.name and
                  (not cross_speaker or u.speaker != t.speaker)]
        d = [(S.dtw(t.feat, u.feat, with_path=False)[0], u) for u in others]
        dp = min([di for di, u in d if u.label == C.POS_LABEL], default=np.inf)
        dn = min([di for di, u in d if u.label != C.POS_LABEL], default=np.inf)
        best = min(d, key=lambda p: p[0])[1] if d else None
        rows.append(dict(name=t.name, label=t.label, speaker=t.speaker, d_pos=dp, d_neg=dn,
                         nearest=best.name if best else ""))
    return rows


def sweep(rows, reject_neg):
    pos = np.array([r["label"] == C.POS_LABEL for r in rows])
    dp = np.array([r["d_pos"] for r in rows])
    ok_neg = np.array([(not reject_neg) or r["d_pos"] <= r["d_neg"] for r in rows])
    ths = np.unique(np.r_[dp[np.isfinite(dp)], 0, np.nanmax(dp[np.isfinite(dp)]) + 1])
    tpr = np.array([np.mean((dp[pos] < th) & ok_neg[pos]) for th in ths]) if pos.any() else 0 * ths
    fpr = np.array([np.mean((dp[~pos] < th) & ok_neg[~pos]) for th in ths]) if (~pos).any() else 0 * ths
    return ths, tpr, fpr


def eval_templates(args):
    rows = leave_one_out(args.cross_speaker)
    mode = ("cross" if args.cross_speaker else "loo") + ("_nocmvn" if args.no_cmvn else "")
    n_pos = sum(r["label"] == C.POS_LABEL for r in rows)
    print(f"{len(rows)} utterances ({n_pos} six_seven, {len(rows) - n_pos} negatives), mode {mode}")
    ths, tpr, fpr = sweep(rows, C.DTW_REJECT_NEG)
    _, tpr0, fpr0 = sweep(rows, False)
    k = int(np.argmax(tpr - fpr))
    # the middle of the best plateau is safer than its edge
    best = np.where((tpr - fpr) == (tpr - fpr)[k])[0]
    th = float(np.mean(ths[[best[0], min(best[-1] + 1, len(ths) - 1)]]))
    o = np.lexsort((tpr0, fpr0))                          # area under the ROC (trapezoids)
    auc = float(np.sum(np.diff(fpr0[o]) * (tpr0[o][1:] + tpr0[o][:-1]) / 2))
    print(f"suggested DTW_THRESHOLD = {th:.2f}  ->  TPR {tpr[k]:.2f}, FPR {fpr[k]:.2f} "
          f"(with nearest-negative rule = {C.DTW_REJECT_NEG}); AUC (distance only) {auc:.3f}")
    print(f"current config.DTW_THRESHOLD = {C.DTW_THRESHOLD}")
    print("\nper label: median distance to nearest six_seven template")
    for lab in sorted({r["label"] for r in rows}):
        d = [r["d_pos"] for r in rows if r["label"] == lab]
        acc = [(r["d_pos"] < th and (not C.DTW_REJECT_NEG or r["d_pos"] <= r["d_neg"]))
               for r in rows if r["label"] == lab]
        print(f"  {lab:10s} n={len(d):2d}  median {np.median(d):.2f}  "
              f"{'hit' if lab == C.POS_LABEL else 'false hit'} rate {np.mean(acc):.2f}")
    errs = [r for r in rows if (r["label"] == C.POS_LABEL) != (r["d_pos"] < th and
            (not C.DTW_REJECT_NEG or r["d_pos"] <= r["d_neg"]))]
    for r in errs:
        print(f"  error: {r['name']} (d_pos {r['d_pos']:.2f}, d_neg {r['d_neg']:.2f}, nearest {r['nearest']})")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"speech_eval_{mode}")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    labs = sorted({r["label"] for r in rows}, key=lambda s: s != C.POS_LABEL)
    data = [[r["d_pos"] for r in rows if r["label"] == lab] for lab in labs]
    try:
        ax[0].boxplot(data, orientation="horizontal")    # matplotlib >= 3.10
    except TypeError:
        ax[0].boxplot(data, vert=False)
    ax[0].set_yticks(range(1, len(labs) + 1))
    ax[0].set_yticklabels(labs)
    ax[0].axvline(th, color="r", ls="--", label=f"threshold {th:.2f}")
    ax[0].set_xlabel("DTW distance to nearest six_seven template")
    ax[0].legend()
    ax[1].plot(fpr0, tpr0, ".-", label=f"distance only (AUC {auc:.2f})")
    ax[1].plot(fpr, tpr, ".-", label="+ nearest-negative rule")
    ax[1].plot(fpr[k], tpr[k], "ro")
    ax[1].set_xlabel("false positive rate")
    ax[1].set_ylabel("true positive rate")
    ax[1].set_title("ROC (leave-one-out)")
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=110)
    print(f"\nsaved {os.path.relpath(out, ROOT)}.png / .csv")
    if not args.no_show:
        plt.show()


def eval_session(args):
    folder = args.session
    meta = json.load(open(os.path.join(folder, "meta.json")))
    audio, fs = sf.read(os.path.join(folder, "audio.wav"))
    rec = S.make_recognizer(args.method)
    print(f"{len(rec.templates)} templates ({rec.n_pos} six_seven), threshold {rec.threshold}")
    evs = S.detect_events(audio, fs, meta["t_audio0"], rec)
    print(f"{'t0':>6} {'t1':>6} {'six':>6} {'seven':>6} {'dist':>5} {'neg':>5} hit  nearest")
    for e in evs:
        print(f"{e.t0:6.2f} {e.t1:6.2f} {e.t_six:6.2f} {e.t_seven:6.2f} {e.dist:5.2f} "
              f"{e.dist_neg:5.2f} {'YES' if e.hit else ' - '}  {e.best}")
    with open(os.path.join(folder, "speech_events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t0", "t1", "t_six", "t_seven", "dist", "dist_neg", "hit", "best",
                    "level_db", "pitch_st"])
        for e in evs:
            w.writerow([e.t0, e.t1, e.t_six, e.t_seven, e.dist, e.dist_neg, int(e.hit), e.best,
                        e.level_db, e.pitch_st])
    ta0 = meta["t_audio0"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.specgram(audio + 1e-9, NFFT=512, Fs=fs, noverlap=352, xextent=(ta0, ta0 + len(audio) / fs),
                cmap="magma", vmin=-140, vmax=-20)
    for e in evs:
        ax.axvspan(e.t0, e.t1, color="lime" if e.hit else "gray", alpha=0.25)
        ax.text(e.t0, 7600, f"{e.dist:.1f}", color="w", fontsize=8)
        for tt, col in ((e.t_six, "lime"), (e.t_seven, "cyan")):
            if np.isfinite(tt):
                ax.axvline(tt, color=col, lw=1)
    ax.set_ylim(0, 8000)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("Hz")
    ax.set_title(f"{os.path.basename(folder)}: speech segments (green = hit, number = DTW dist), "
                 f"onsets six (green) / seven (cyan)")
    fig.tight_layout()
    out = os.path.join(folder, "plot_speech.png")
    fig.savefig(out, dpi=110)
    print(f"saved {out} and speech_events.csv")
    if not args.no_show:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None, help="session folder: detect events in its audio.wav")
    ap.add_argument("--cross-speaker", action="store_true")
    ap.add_argument("--no-cmvn", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--method", default=None, choices=["kws", "dtw"],
                    help="recogniser for --session (default config.SPEECH_METHOD)")
    args = ap.parse_args()
    if args.no_cmvn:
        C.USE_CMVN = False
    if args.session:
        eval_session(args)
    else:
        eval_templates(args)


if __name__ == "__main__":
    main()
