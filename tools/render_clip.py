"""Render a recorded session as a video clip with the app's screen AND the recorded
sound (for the 5-min presentation video / demo backup).

Usage (from final/):
    uv run tools/render_clip.py data/sessions/<folder>                 # -> results/clip_<folder>.mp4
    uv run tools/render_clip.py data/sessions/<folder> --game          # game screen: the rounds are
                                                                       # replayed when they were played live
    uv run tools/render_clip.py data/sessions/<folder> --start 5 --end 40   # cut (s)

Steps: the app replays the session headless (Pose + speech + fusion + UI, written at the
recording's frame rate), then ffmpeg adds the session's audio.wav shifted by its start
time (t_audio0 - first frame time, same clock as the app) and encodes H.264 + AAC
(veryfast, CRF 23 -> well under the 60 MB limit for a few minutes)."""
import argparse, json, os, subprocess, sys, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C   # noqa: E402


def live_rounds(folder, meta):
    """Rounds played during a recorded session, in session time, from its app log
    (data/app_logs/<same timestamp>.jsonl). The log uses the app clock, the session its own
    clock: the offset is found by matching the logged "six seven" phrases with the ones the
    speech detector finds in the recorded audio. Returns "T:N,..." for app.py --rounds
    (T = countdown start), or None."""
    stamp = "_".join(os.path.basename(folder.rstrip("/\\")).split("_")[-2:])
    log = os.path.join(ROOT, "data", "app_logs", stamp + ".jsonl")
    if not os.path.exists(log):
        print(f"no app log {log} -> no rounds")
        return None
    L = [json.loads(l) for l in open(log)]
    starts = [e for e in L if e["kind"] == "round_start"]
    hits = np.array([e["t_six"] for e in L if e["kind"] == "speech" and e["hit"]])
    if not starts or len(hits) == 0:
        return None
    import soundfile as sf
    import kws_stream as KS
    a, fs = sf.read(os.path.join(folder, "audio.wav"))
    a = a if a.ndim == 1 else a.mean(axis=1)
    rep = np.array([e.t_six for e in KS.detect_phrases(a, fs, meta["t_audio0"]) if e.hit])
    if len(rep) == 0:
        return None
    d = np.array([h - rep[np.argmin(np.abs(rep - (h - off0)))]
                  for off0 in [np.median(hits) - np.median(rep)] for h in hits])
    off = float(np.median(d[np.abs(d - np.median(d)) < 0.3]))  # app clock - session clock
    n_of = {round(x, 2): i + 1 for i, x in enumerate(C.GAME_DURATIONS_S)}
    out = []
    for e in starts:
        t_cd = e["t"] - off - C.GAME_COUNTDOWN_S
        n = n_of.get(round(e["duration"], 2), 2)
        out.append(f"{max(t_cd, 0.0):.2f}:{n}")
    print(f"live rounds (session time of the countdown : length): {','.join(out)} (clock offset {off:.2f} s)")
    return ",".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--game", action="store_true", help="game mode: replay the rounds played live (else a 67/2 s round at the start)")
    ap.add_argument("--start", type=float, default=None, help="cut: start time in the clip (s)")
    ap.add_argument("--end", type=float, default=None, help="cut: end time in the clip (s)")
    args = ap.parse_args()
    folder = os.path.abspath(args.folder)
    name = os.path.basename(folder.rstrip("/\\"))
    out = args.out or os.path.join(ROOT, "results", f"clip_{name}.mp4")
    meta = json.load(open(os.path.join(folder, "meta.json")))

    tmp = os.path.join(tempfile.gettempdir(), f"render_{name}.mp4")
    cmd = [sys.executable, os.path.join(ROOT, "code", "app.py"), "--replay", folder,
           "--headless", "--fast", "--out", tmp]
    if args.game:
        rounds = live_rounds(folder, meta)
        cmd += ["--rounds", rounds] if rounds else ["--auto-start", "--duration", "2"]
    else:
        cmd += ["--free"]
    print("rendering the app screen ...")
    subprocess.run(cmd, check=True)

    # audio offset: first video frame is at frames.csv[0] (session clock, webcam delay
    # handled like the app does), audio starts at t_audio0
    f = os.path.join(folder, "frames.csv")
    t_first = float(np.loadtxt(f, skiprows=1, ndmin=1)[0]) if os.path.exists(f) else 0.0
    t_first -= C.VIDEO_LATENCY_S - meta.get("video_latency_applied", 0.0)
    delay = meta["t_audio0"] - t_first                 # > 0: audio starts after the video
    ff = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp]
    if delay >= 0:
        ff += ["-itsoffset", f"{delay:.3f}", "-i", os.path.join(folder, "audio.wav")]
    else:
        ff += ["-ss", f"{-delay:.3f}", "-i", os.path.join(folder, "audio.wav")]
    ff += ["-map", "0:v", "-map", "1:a"]
    if args.start is not None:
        ff += ["-ss", str(args.start)]
    if args.end is not None:
        ff += ["-to", str(args.end)]
    ff += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-shortest", out]
    print("adding sound + encoding ...")
    subprocess.run(ff, check=True)
    os.remove(tmp)
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB, audio offset {1000 * delay:+.0f} ms)")


if __name__ == "__main__":
    main()
