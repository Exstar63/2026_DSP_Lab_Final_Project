"""Render a recorded session as a video clip with the app's screen AND the recorded
sound (for the 5-min presentation video / demo backup).

Usage (from final/):
    uv run tools/render_clip.py data/sessions/<folder>                 # -> results/clip_<folder>.mp4
    uv run tools/render_clip.py data/sessions/<folder> --game          # game screen instead of free play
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--game", action="store_true", help="game mode (auto-starts a 67/2 s round)")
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
    cmd += ["--auto-start", "--duration", "2"] if args.game else ["--free"]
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
