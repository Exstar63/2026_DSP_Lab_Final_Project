"""Measure the audio-video offset from a clap take.

Record:  uv run tools/record_session.py --name clapsync --seconds 8
         (hands still in front of the chest, 3-6 separate claps ~1-2 s apart, no waving)
Run:     uv run tools/check_sync.py [data/sessions/clapsync_...]   (default: newest clapsync)

Audio: each clap is a broadband click -> high-pass 2 kHz, Hilbert envelope, 200 Hz
       smoothing, peaks > floor + 25 dB, onset = half-way crossing before the peak.
Video: the hands move fastest right before they meet, so the frame-difference energy in
       a box around the wrists (from track_pose.csv) peaks at the clap; parabolic
       interpolation gives sub-frame time.
Prints video - audio for every clap and the mean. Uses the raw frame times (no delay
correction), so the mean is the webcam delay to put in config.VIDEO_LATENCY_S."""
import glob, json, os, sys

import numpy as np
import cv2
import soundfile as sf
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from tracks import read_csv   # noqa: E402


def audio_claps(folder, meta):
    a, fs = sf.read(os.path.join(folder, "audio.wav"))
    h = signal.sosfilt(signal.butter(4, 2000, "highpass", fs=fs, output="sos"), a)
    env = np.abs(signal.hilbert(h))                                    # amplitude envelope
    env = signal.sosfiltfilt(signal.butter(2, 200, fs=fs, output="sos"), env)
    db = 20 * np.log10(env + 1e-9)
    floor = np.percentile(db, 50)
    pk, _ = signal.find_peaks(db, height=floor + 25, distance=int(0.5 * fs))
    on = []
    for p in pk:
        thr = floor + 0.5 * (db[p] - floor)
        s = p
        while s > 0 and db[s] > thr:
            s -= 1
        on.append(s / fs + meta["t_audio0"])
    return np.array(on)


def video_motion(folder, meta):
    tr = read_csv(os.path.join(folder, "track_pose.csv"))
    t = tr["t"] + meta.get("video_latency_applied", 0.0)               # back to raw read times
    W, H = meta["width"], meta["height"]
    cx = int(np.nanmedian((tr["xL"] + tr["xR"]) / 2) * W)               # box around the wrists
    cy = int((1 - np.nanmedian((tr["yL"] + tr["yR"]) / 2)) * H)
    sw = int(np.nanmedian(tr["scale"]) * H)                              # shoulder width in px
    y0, y1, x0, x1 = max(0, cy - sw), min(H, cy + sw), max(0, cx - sw), min(W, cx + sw)
    cap = cv2.VideoCapture(os.path.join(folder, "video.mp4"))
    prev, me = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
        me.append(0.0 if prev is None else float(np.mean(np.abs(g - prev))))
        prev = g
    n = min(len(me), len(t))
    return t[:n], np.array(me[:n])


def main():
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        cand = sorted(glob.glob(os.path.join(ROOT, "data", "sessions", "clapsync*")),
                      key=os.path.getmtime)
        if not cand:
            sys.exit("no clapsync session")
        folder = cand[-1]
    meta = json.load(open(os.path.join(folder, "meta.json")))
    on = audio_claps(folder, meta)
    t, me = video_motion(folder, meta)
    off = []
    for ta in on:
        k = int(np.argmin(np.abs(t - ta)))
        lo, hi = max(1, k - 3), min(len(me) - 2, k + 4)
        i = lo + int(np.argmax(me[lo:hi + 1]))                          # motion peak near the clap
        a, b, c = me[i - 1:i + 2]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        tv = t[i] + d * (t[i + 1] - t[i - 1]) / 2
        off.append(tv - ta)
        print(f"clap  audio {ta:7.3f} s   video {tv:7.3f} s   video - audio {1000 * (tv - ta):+5.0f} ms")
    off = np.array(off)
    if len(off):
        print(f"{len(off)} claps: video - audio = {1000 * off.mean():+.0f} +/- {1000 * off.std():.0f} ms "
              f"(frame period {1000 / meta['fps_measured']:.0f} ms)")


if __name__ == "__main__":
    main()
