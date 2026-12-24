"""Shrink a video to a target file size (default 48 MB, under the 50 MB limit) at 1280x720.

Usage (from final/):
    uv run tools/compress_video.py demo_video.mp4                 # -> demo_video_48MB.mp4
    uv run tools/compress_video.py demo_video.mp4 --mb 45 --fps 30

How: the size limit fixes the average bitrate, bitrate = size / duration
(48 MB over 5 min = 1.28 Mbit/s for video + audio). Two-pass H.264 spends exactly that
budget, giving more bits to motion (the live demo) and almost none to still slides,
so 720p30 at ~1.2 Mbit/s still looks clean.

ffmpeg: uses the one on the PATH, otherwise the copy bundled with the imageio-ffmpeg package
(Windows without ffmpeg installed: `uv run --with imageio-ffmpeg tools/compress_video.py ...`).
"""
import argparse, os, re, shutil, subprocess, sys, tempfile


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Run:  uv run --with imageio-ffmpeg tools/compress_video.py <video>\n"
                 "(or install ffmpeg:  winget install Gyan.FFmpeg  and open a new terminal)")


FFMPEG = None


def duration(path):
    """Length in seconds, read from ffmpeg's own info output (no ffprobe needed)."""
    if not os.path.exists(path):
        sys.exit(f"file not found: {path}")
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    if not m:
        sys.exit(f"could not read the length of {path}:\n{err[-500:]}")
    h, mi, se = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mb", type=float, default=55.0, help="target size in MB (1 MB = 10^6 bytes)")
    ap.add_argument("--audio-kbps", type=int, default=96)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    global FFMPEG
    FFMPEG = ffmpeg_exe()
    dur = duration(args.src)
    total_kbps = args.mb * 8e6 / dur / 1000 * 0.97          # 3 % headroom for the mp4 container
    v_kbps = int(total_kbps - args.audio_kbps)
    if v_kbps < 300:
        sys.exit(f"{dur:.0f} s does not fit in {args.mb} MB at {args.width}x{args.height} "
                 f"(only {v_kbps} kbit/s left for video)")
    out = args.out or os.path.splitext(args.src)[0] + f"_{args.mb:g}MB.mp4"
    print(f"{dur:.1f} s -> video {v_kbps} kbit/s + audio {args.audio_kbps} kbit/s")

    vf = (f"scale={args.width}:{args.height}:force_original_aspect_ratio=decrease,"
          f"pad={args.width}:{args.height}:(ow-iw)/2:(oh-ih)/2,fps={args.fps},format=yuv420p")
    common = [FFMPEG, "-y", "-loglevel", "error", "-stats", "-i", args.src, "-vf", vf,
              "-c:v", "libx264", "-preset", "slow", "-b:v", f"{v_kbps}k",
              "-maxrate", f"{2 * v_kbps}k", "-bufsize", f"{4 * v_kbps}k"]
    log = os.path.join(tempfile.gettempdir(), "compress_video_2pass")
    null = "NUL" if os.name == "nt" else "/dev/null"
    print("pass 1/2 ...")
    subprocess.run(common + ["-pass", "1", "-passlogfile", log, "-an", "-f", "mp4", null], check=True)
    print("pass 2/2 ...")
    subprocess.run(common + ["-pass", "2", "-passlogfile", log, "-c:a", "aac", "-b:a",
                             f"{args.audio_kbps}k", "-movflags", "+faststart", out], check=True)
    for f in os.listdir(tempfile.gettempdir()):
        if f.startswith("compress_video_2pass"):
            try:
                os.remove(os.path.join(tempfile.gettempdir(), f))
            except OSError:
                pass
    print(f"saved {out}: {os.path.getsize(out) / 1e6:.1f} MB, {dur:.1f} s")


if __name__ == "__main__":
    main()
