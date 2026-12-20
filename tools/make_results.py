"""All report figures and numbers -> results/ (+ results/metrics.txt).

Usage (from final/):  uv run tools/make_results.py            # all experiments
                      uv run tools/make_results.py B D        # only some
Every number in the report should come from here (data in data/sessions, data/templates).

A  tracking   MediaPipe Hands vs Pose on the same videos (both-found %, corr(yL, yR))
B  sync       audio-video offset from the clap take
C  speech     KWS accuracy vs SNR (Speech Commands only vs + own voice / w300 noise) and
              phrases found by the VAD pipeline vs the streaming KWS on our recordings
D  onsets     word-onset methods vs hand labels (TA extension 1)
E  waves      hand periods per "six seven", normal vs fast chant
F  latency    reaction time of the live panel vs the 2 s detection window
G  distract   detection on distractor takes (needs together / speechonly / ... sessions)"""
import glob, json, os, re, sys, time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import config as C                                     # noqa: E402
import motion as M                                     # noqa: E402
from tracks import read_csv, TrackObs                  # noqa: E402

RES = os.path.join(ROOT, "results")
COL, FULL = 3.5, 7.16                                  # IEEE column / page width (in)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.0, "lines.markersize": 3})
SES = os.path.join(ROOT, "data", "sessions")
LINES = []


def log(s=""):
    print(s)
    LINES.append(s)


def session(prefix):
    """Newest session folder whose name starts with prefix (None if missing)."""
    c = sorted(glob.glob(os.path.join(SES, prefix + "*")))
    return c[-1] if c else None


def load_audio(folder):
    meta = json.load(open(os.path.join(folder, "meta.json")))
    a, fs = sf.read(os.path.join(folder, "audio.wav"))
    return a, fs, meta["t_audio0"]


def hiss_onsets(a, fs, t0):
    """/s/ hiss onsets (4-8 kHz envelope rises): every "six" and "seven" starts with one.
    Used as an automatic reference on long recordings (no hand labels there)."""
    h = signal.sosfilt(signal.butter(4, [4000, 7900], "bandpass", fs=fs, output="sos"), a)
    env = signal.sosfiltfilt(signal.butter(2, 30, fs=fs, output="sos"), np.abs(h))
    db = 20 * np.log10(env + 1e-9)
    fl = np.percentile(db, 30)
    pk, _ = signal.find_peaks(db, height=fl + 12, distance=int(0.12 * fs))
    on = []
    for p in pk:
        q = p
        while q > 0 and db[q] > fl + 6:
            q -= 1
        on.append(q / fs + t0)
    return np.array(on)


def save(fig, name):
    """PNG for viewing + vector PDF for the LaTeX report (captions carry the titles)."""
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(RES, name), dpi=200)
    fig.savefig(os.path.join(RES, name[:-4] + ".pdf"))
    plt.close(fig)
    log(f"  -> results/{name} (+ .pdf)")


# ---------------------------------------------------------------- A tracking
def exp_tracking():
    log("== A  tracking: MediaPipe Hands vs Pose (same videos)")
    from plot_session import load_track, analyse
    rows = []
    for pre in ("test67_", "test67b_", "test67c_2", "test67c_array", "good67_"):
        f = session(pre)
        if f is None:
            continue
        r = {"take": os.path.basename(f)[:-16]}
        for tr in ("hands", "pose"):
            if not os.path.exists(os.path.join(f, f"track_{tr}.csv")) and not (tr == "hands" and os.path.exists(os.path.join(f, "hands.csv"))):
                continue
            t, yL, yR, sc = load_track(f, tr)
            both = np.mean(~np.isnan(yL) & ~np.isnan(yR))
            tc, cc = analyse(t, yL, yR, sc)[5:7]
            r[tr] = (100 * both, float(np.median(cc)), 100 * float(np.mean(cc < C.CORR_PASS)))
        rows.append(r)
    log(f"  {'take':14s} {'Hands: both % / corr / pass %':32s} {'Pose: both % / corr / pass %'}")
    for r in rows:
        h = r.get("hands")
        p = r.get("pose")
        hs = f"{h[0]:5.1f} / {h[1]:+.2f} / {h[2]:5.1f}" if h else "-"
        ps = f"{p[0]:5.1f} / {p[1]:+.2f} / {p[2]:5.1f}" if p else "-"
        log(f"  {r['take']:14s} {hs:32s} {ps}")
    f = session("test67b_")
    if f:
        fig, ax = plt.subplots(3, 1, figsize=(FULL, 4.0), sharex=True)
        for k, tr in enumerate(("hands", "pose")):
            t, yL, yR, sc = load_track(f, tr)
            tu, a, b, af, bf, tc, cc = analyse(t, yL, yR, sc)
            ax[k].plot(tu, af, label="left")
            ax[k].plot(tu, bf, label="right")
            unit = "palm sizes" if tr == "hands" else "shoulder widths"
            both = 100 * np.mean(~np.isnan(yL) & ~np.isnan(yR))
            ax[k].set_title(f"MediaPipe {tr.capitalize()}: band-passed heights (both found {both:.0f} % of frames)")
            ax[k].set_ylabel(f"height ({unit})")
            ax[k].legend(loc="upper right")
            ax[2].plot(tc, cc, ".-", label=tr.capitalize())
        ax[2].axhline(C.CORR_PASS, color="r", ls="--", label=f"pass < {C.CORR_PASS}")
        ax[2].set_ylim(-1.05, 1.05)
        ax[2].set_ylabel("corr(yL, yR)")
        ax[2].set_xlabel("time (s)")
        ax[2].set_title("sliding correlation, 2 s window (-1 = anti-phase = a 67)")
        ax[2].legend(loc="upper right")
        save(fig, "A_tracking_hands_vs_pose.png")


# ---------------------------------------------------------------- B sync
def exp_sync():
    log("== B  audio-video sync (clap take)")
    import check_sync as CS
    f = session("clapsync")
    if f is None:
        log("  no clapsync session")
        return
    meta = json.load(open(os.path.join(f, "meta.json")))
    on = CS.audio_claps(f, meta)
    t, me = CS.video_motion(f, meta)
    off, tv_all = [], []
    for ta in on:
        k = int(np.argmin(np.abs(t - ta)))
        lo, hi = max(1, k - 3), min(len(me) - 2, k + 4)
        i = lo + int(np.argmax(me[lo:hi + 1]))
        a_, b_, c_ = me[i - 1:i + 2]
        d = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) != 0 else 0.0
        tv = t[i] + d * (t[i + 1] - t[i - 1]) / 2
        off.append(tv - ta)
        tv_all.append(tv)
    off = np.array(off)
    log(f"  {len(off)} claps: motion peak - audio click = {1000 * off.mean():+.0f} +/- {1000 * off.std():.0f} ms "
        f"(frame period {1000 / meta['fps_measured']:.1f} ms); correction used: {1000 * C.VIDEO_LATENCY_S:.0f} ms")
    a, fs, t0 = load_audio(f)
    fig, ax = plt.subplots(2, 1, figsize=(COL, 2.8), sharex=True)
    ta_ = t0 + np.arange(len(a)) / fs
    ax[0].plot(ta_, a, lw=0.5)
    for x in on:
        ax[0].axvline(x, color="r", ls="--")
    ax[0].set_ylabel("amplitude")
    ax[0].set_title("microphone, clap onsets (red)")
    ax[1].plot(t, me, ".-")
    for x in tv_all:
        ax[1].axvline(x, color="g", ls="--")
    ax[1].set_ylabel("frame difference (grey levels)")
    ax[1].set_xlabel("time (s, raw frame times)")
    ax[1].set_title("video, hand motion energy (green = hands meet)")
    save(fig, "B_sync_claps.png")


# ---------------------------------------------------------------- C speech
def parse_kws_metrics(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(clean|\d+ dB)\s+acc ([0-9.]+)\s+noise ([0-9.]+)\s+other ([0-9.]+)\s+seven ([0-9.]+)\s+six ([0-9.]+)", line)
        if m:
            out[m.group(1)] = [float(x) for x in m.groups()[1:]]
    return out


def exp_speech():
    log("== C  speech: KWS accuracy and phrase detection")
    import joblib
    import kws_stream as KS
    import speech
    from kws import KWSRecognizer
    old_f = os.path.join(RES, "kws_metrics_sc_only.txt")
    new_f = os.path.join(RES, "kws_metrics.txt")
    if os.path.exists(old_f) and os.path.exists(new_f):
        o, n = parse_kws_metrics(old_f), parse_kws_metrics(new_f)
        log("  word accuracy on held-out Speech Commands speakers (noise / other / seven / six):")
        for snr in o:
            log(f"    {snr:6s} SC only {o[snr][0]:.3f}   + own voice & w300 noise {n[snr][0]:.3f}")
        fig, ax = plt.subplots(figsize=(COL, 2.1))
        labs = list(o)
        x = np.arange(len(labs))
        ax.plot(x, [o[k][0] for k in labs], "o-", label="Speech Commands only")
        ax.plot(x, [n[k][0] for k in labs], "s-", label="+ own voice, w300 room noise")
        ax.set_xticks(x, labs)
        ax.set_xlabel("SNR of the added noise")
        ax.set_ylabel("4-class accuracy")
        ax.set_ylim(0.7, 1.0)
        ax.grid(alpha=0.3)
        ax.legend()
        save(fig, "C_kws_accuracy_vs_snr.png")
    old = joblib.load(os.path.join(ROOT, "models", "kws_sc_only.joblib"))
    new = joblib.load(os.path.join(ROOT, "models", "kws.joblib"))
    takes = [("test67c_array", "laptop mic, normal"), ("test67c_2", "w300, normal"),
             ("good67_", "w300, normal"), ("live1_", "w300, live round"),
             ("full_fix_2", "w300, live, fast"), ("clapsync", "claps only")]
    log("  phrases recognised (reference = /s/ hiss pairs, approximate):")
    log(f"    {'take':22s} {'ref':>4s} {'VAD+KWS(new)':>13s} {'stream(SC only)':>16s} {'stream(new)':>12s}")
    res = []
    for pre, desc in takes:
        f = session(pre)
        if f is None:
            continue
        a, fs, t0 = load_audio(f)
        ref = len(hiss_onsets(a, fs, t0)) // 2 if pre != "clapsync" else 0
        C.KWS_STREAM = False
        vad = sum(e.hit for e in speech.detect_events(a, fs, t0, KWSRecognizer(new)))
        s_old = sum(e.hit for e in KS.detect_phrases(a, fs, t0, old))
        s_new = sum(e.hit for e in KS.detect_phrases(a, fs, t0, new))
        res.append((desc, ref, vad, s_old, s_new))
        log(f"    {os.path.basename(f)[:22]:22s} {ref:4d} {vad:13d} {s_old:16d} {s_new:12d}   ({desc})")
    if res:
        fig, ax = plt.subplots(figsize=(FULL, 2.0))
        x = np.arange(len(res))
        w = 0.2
        ax.bar(x - 1.5 * w, [r[1] for r in res], w, label="reference (~hiss pairs)", color="grey")
        ax.bar(x - 0.5 * w, [r[2] for r in res], w, label="VAD segments + KWS")
        ax.bar(x + 0.5 * w, [r[3] for r in res], w, label="streaming KWS, SC-only model")
        ax.bar(x + 1.5 * w, [r[4] for r in res], w, label="streaming KWS, retrained")
        ax.set_xticks(x, [r[0] for r in res], rotation=15)
        ax.set_ylabel('"six seven" phrases recognised')
        ax.legend(fontsize=8)
        save(fig, "C_phrases_vad_vs_stream.png")


# ---------------------------------------------------------------- D onsets
def exp_onsets():
    log("== D  word onsets vs hand labels (TA extension 1), 11 hand-labelled templates")
    import glob as g
    import kws_stream as KS
    from kws import KWSRecognizer
    noise, _ = sf.read(os.path.join(ROOT, "data", "noise", "room_kyle_05.wav")) \
        if os.path.exists(os.path.join(ROOT, "data", "noise", "room_kyle_05.wav")) else (np.zeros(48000), 16000)
    rec = KWSRecognizer()
    pad = 1.0
    errs = {k: {"six": [], "seven": []} for k in ("stream edge", "/s/-vowel rule", "hiss 4-8 kHz")}
    n = 0
    for js in sorted(g.glob(os.path.join(ROOT, "data", "templates", "*", "six_seven_*.json"))):
        meta = json.load(open(js))
        if meta.get("onsets") != "hand" or meta.get("t_seven") is None:
            continue
        x, fs = sf.read(js[:-5] + ".wav")
        y = np.concatenate([noise[:int(pad * fs)], x, noise[int(pad * fs):int((pad + 1.5) * fs)]])
        true = {"six": pad + meta["t_six"], "seven": pad + meta["t_seven"]}
        n += 1
        ev = [e for e in KS.detect_phrases(y, fs, 0.0) if e.hit]
        if ev:
            errs["stream edge"]["six"].append(ev[0].t_six - true["six"])
            errs["stream edge"]["seven"].append(ev[0].t_seven - true["seven"])
        e2 = [e for e in rec.recognize_all(y, 0.0, fs, seg=(pad - 0.05, pad + len(x) / fs + 0.05)) if e.hit]
        if e2:
            errs["/s/-vowel rule"]["six"].append(e2[0].t_six - true["six"])
            errs["/s/-vowel rule"]["seven"].append(e2[0].t_seven - true["seven"])
        hs = hiss_onsets(y, fs, 0.0)
        hs = hs[(hs > pad - 0.1) & (hs < pad + len(x) / fs)]
        if len(hs) >= 2:
            errs["hiss 4-8 kHz"]["six"].append(hs[0] - true["six"])
            errs["hiss 4-8 kHz"]["seven"].append(hs[1] - true["seven"])
    log(f"  {n} templates; error = detected - hand label (ms), mean +/- std, [found]")
    for k, d in errs.items():
        s = "   ".join(f"{w}: {1000 * np.mean(v):+.0f} +/- {1000 * np.std(v):.0f} [{len(v)}]" if v else f"{w}: -"
                       for w, v in d.items())
        log(f"    {k:24s} {s}")
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    data, labs = [], []
    for k, d in errs.items():
        for w in ("six", "seven"):
            data.append(1000 * np.array(d[w]) if d[w] else np.array([np.nan]))
            labs.append(f"{w}\n" + {"stream edge": "edge", "/s/-vowel rule": "s-V rule", "hiss 4-8 kHz": "hiss"}.get(k, k))
    try:
        ax.boxplot(data, tick_labels=labs)
    except TypeError:                                   # matplotlib < 3.9
        ax.boxplot(data, labels=labs)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("onset error (ms)")
    ax.tick_params(axis="x", labelsize=6)
    save(fig, "D_onsets_vs_hand_labels.png")


# ---------------------------------------------------------------- E waves
def replay_fusion(folder):
    """Recorded tracks + streaming speech events through fusion and scoring (no Pose
    rerun, no UI). Events arrive 0.9 s after their "seven" (like live)."""
    import kws_stream as KS
    from fusion import Fusion
    from scoring import Scorer
    meta = json.load(open(os.path.join(folder, "meta.json")))
    sh = C.VIDEO_LATENCY_S - meta.get("video_latency_applied", 0.0)
    d = read_csv(os.path.join(folder, "track_pose.csv"))
    a, fs, t0 = load_audio(folder)
    evs = sorted(KS.detect_phrases(a, fs, t0), key=lambda e: e.t1)
    buf, sc = M.MotionBuffer(), Scorer()
    fu = Fusion(buf, sc)
    out, k = [], 0
    for r in d:
        t = r["t"] - sh
        buf.add(TrackObs(t=t, yL=r["yL"], yR=r["yR"], scale=r["scale"]))
        while k < len(evs) and evs[k].t1 + 0.5 <= t:
            fu.add_speech(evs[k])
            k += 1
        out += fu.update(t)
    return out, sc


def exp_waves():
    log("== E  hand periods (waves) per 'six seven'")
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    bins = np.arange(0, 4.01, 0.2)
    for pre, lab in (("good67_", "normal chant (good67)"), ("live1_", "live round 1"), ("full_fix_2", "live, fast")):
        f = session(pre)
        if f is None:
            continue
        outs, sc = replay_fusion(f)
        w = np.array([o.result.waves for o in outs if o.kind == "hit" and np.isfinite(o.result.waves)])
        miss = sum(1 for o in outs if o.kind == "miss" and "waves" in o.text)
        f0 = [o.motion.f0 for o in outs if o.kind == "hit"]
        log(f"  {lab:22s} {len(w)} x 67, waves median {np.median(w):.2f} (IQR {np.percentile(w, 25):.2f}-{np.percentile(w, 75):.2f}), "
            f"too-few-waves misses {miss}, hand f0 median {np.nanmedian(f0):.2f} Hz, total {sc.total_points} pts")
        ax.hist(np.clip(w, 0, 4), bins=bins, alpha=0.5, label=f"{lab} (n={len(w)})")
    ax.axvline(C.WAVES_PASS, color="r", ls="--", label=f"pass >= {C.WAVES_PASS}")
    for x in (2.0, 3.0):
        ax.axvline(x, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel('hand periods per "six seven" (waves)')
    ax.set_ylabel("count")
    ax.legend(fontsize=6, loc="upper right")
    save(fig, "E_waves_per_phrase.png")


# ---------------------------------------------------------------- F latency
def exp_latency():
    log("== F  live panel reaction time (synthetic: anti-phase 1.8 Hz -> still at 5 s -> in phase at 7.5 s)")
    fs = 30.0
    t = np.arange(0, 10, 1 / fs)
    s = 0.3 * np.sin(2 * np.pi * 1.8 * t)
    yL = np.where(t < 5, s, np.where(t < 7.5, 0, s)) + 0.5
    yR = np.where(t < 5, -s, np.where(t < 7.5, 0, s)) + 0.5
    curves = {}
    for name in ("2 s window, 0.25 s hop (detection)", "live readout (1 s, every frame)"):
        buf = M.MotionBuffer()
        st, ok_t = None, []
        tr = {}
        for ti, a, b in zip(t, yL, yR):
            buf.add(TrackObs(t=ti, yL=a, yR=b, scale=1.0))
            f = buf.latest() if name.startswith("2 s") else buf.live()
            ok_t.append((ti, f.corr, f.ok))
            lab = "OK" if f.ok else f.reason
            if lab != st:
                tr[lab] = tr.get(lab, ti)
                st = lab
        curves[name] = np.array(ok_t)
        stop = [x for x in tr.items() if x[0] == "move more" and x[1] > 5]
        tog = [x for x in tr.items() if x[0] == "hands together"]
        log(f"  {name:36s} stop shown {stop[0][1] - 5.0 if stop else float('nan'):.2f} s late, "
            f"in-phase shown {tog[0][1] - 7.5 if tog else float('nan'):.2f} s late")
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for name, c in curves.items():
        ax.plot(c[:, 0], c[:, 1], label=name)
    ax.axvline(5.0, color="k", ls=":")
    ax.axvline(7.5, color="k", ls=":")
    ax.text(5.05, -0.85, "hands stop", fontsize=6)
    ax.text(7.55, -0.85, "in phase", fontsize=6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("corr(yL, yR)")
    ax.legend(fontsize=6, loc="center left")
    save(fig, "F_panel_latency.png")


# ---------------------------------------------------------------- G distractors
def exp_distract():
    log("== G  distractor takes: detection outcome + sub-scores (TA extension 2: score calibration)")
    takes = [("good67_", "good 67"), ("full_fix_2", "good 67, fast"), ("offbeat", "off-beat speech"),
             ("small", "small motion"), ("together", "hands together"), ("speechonly", "speech only"),
             ("motiononly", "motion only"), ("wrongwords", "wrong words")]
    cats = ["67", "hands together", "move more / not alternating", "too few waves", "wrong words", "hint"]
    rows, parts_by = [], {}
    for pre, lab in takes:
        f = session(pre)
        if f is None:
            continue
        outs, sc = replay_fusion(f)
        cnt = dict.fromkeys(cats, 0)
        for o in outs:
            if o.kind == "hit":
                cnt["67"] += 1
            elif o.kind == "hint":
                cnt["hint"] += 1
            elif "together" in o.text:
                cnt["hands together"] += 1
            elif "waves" in o.text:
                cnt["too few waves"] += 1
            elif "wrong words" in o.text:
                cnt["wrong words"] += 1
            else:
                cnt["move more / not alternating"] += 1
        hits = [o.result for o in outs if o.kind == "hit"]
        P = {k: np.nanmean([h.parts[k] for h in hits]) if hits else np.nan for k in C.SCORE_WEIGHTS}
        tot = np.mean([h.total for h in hits]) if hits else np.nan
        rows.append((lab, cnt, tot))
        if hits:
            parts_by[lab] = (P, tot)
        log(f"  {lab:16s} " + "  ".join(f"{k} {v}" for k, v in cnt.items() if v) +
            (f"  | mean 67 score {tot:.1f}: " + " ".join(f"{k[:5]} {v:.0f}" for k, v in P.items() if np.isfinite(v)) if hits else ""))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(FULL, 2.0))
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for c in cats:
        v = np.array([r[1][c] for r in rows], float)
        ax.bar(x, v, 0.6, bottom=bottom, label=c)
        bottom += v
    ax.set_xticks(x, [r[0] for r in rows], rotation=0, fontsize=6)
    ax.set_ylabel("outcomes per take")
    ax.legend(fontsize=6, ncol=3)
    save(fig, "G_distractor_outcomes.png")
    if parts_by:
        fig, ax = plt.subplots(figsize=(FULL, 2.0))
        keys = list(C.SCORE_WEIGHTS)
        w = 0.8 / len(parts_by)
        for i, (lab, (P, tot)) in enumerate(parts_by.items()):
            ax.bar(np.arange(len(keys)) + (i - (len(parts_by) - 1) / 2) * w,
                   [P[k] for k in keys], w, label=f"{lab} (total {tot:.0f})")
        ax.set_xticks(np.arange(len(keys)), keys)
        ax.set_ylabel("mean sub-score (0-100)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)
        save(fig, "G_subscores.png")


EXPS = dict(A=exp_tracking, B=exp_sync, C=exp_speech, D=exp_onsets, E=exp_waves, F=exp_latency, G=exp_distract)


def main():
    os.makedirs(RES, exist_ok=True)
    which = [a.upper() for a in sys.argv[1:]] or list(EXPS)
    t0 = time.time()
    for k in which:
        EXPS[k]()
        log()
    log(f"(make_results {''.join(which)}: {time.time() - t0:.0f} s)")
    name = "metrics.txt" if len(which) == len(EXPS) else f"metrics_{''.join(which)}.txt"
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"saved results/{name}")


if __name__ == "__main__":
    main()
