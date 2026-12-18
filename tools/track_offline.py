"""Run a tracker on a recorded session's video.mp4 -> track_<tracker>.csv.

Usage: uv run tools/track_offline.py data/sessions/<folder> [--tracker pose|hands] [--no-smooth]
Used for (a) old sessions recorded before Pose, (b) the Hands-vs-Pose comparison in the
report, (c) checking the lag of Pose's landmark smoothing (--no-smooth -> track_pose_raw.csv).
Frame times come from frames.csv (or the t column of an older hands.csv)."""
import argparse, os, sys, time

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from pose import PoseTracker, make_tracker   # noqa: E402
from tracks import write_csv                 # noqa: E402


def frame_times(folder):
    f = os.path.join(folder, "frames.csv")
    if os.path.exists(f):
        return np.loadtxt(f, skiprows=1, ndmin=1)
    return np.genfromtxt(os.path.join(folder, "hands.csv"), delimiter=",", names=True)["t"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--tracker", default="pose", choices=["pose", "hands"])
    ap.add_argument("--no-smooth", action="store_true", help="Pose without landmark smoothing")
    args = ap.parse_args()

    t = frame_times(args.folder)
    if args.tracker == "pose" and args.no_smooth:
        tracker, name = PoseTracker(smooth=False), "pose_raw"
    else:
        tracker, name = make_tracker(args.tracker), args.tracker
    cap = cv2.VideoCapture(os.path.join(args.folder, "video.mp4"))
    rows, dt = [], []
    for i in range(len(t)):
        ok, frame = cap.read()                       # frames are already mirrored
        if not ok:
            break
        t0 = time.perf_counter()
        rows.append(tracker.process(frame, t[i]).row())
        dt.append(time.perf_counter() - t0)
    tracker.close()
    out = os.path.join(args.folder, f"track_{name}.csv")
    write_csv(out, rows)
    both = np.mean([not (np.isnan(r[1]) or np.isnan(r[2])) for r in rows])
    print(f"saved {out}: {len(rows)} frames, both {100 * both:.0f} %, "
          f"{1000 * np.median(dt):.0f} ms/frame")


if __name__ == "__main__":
    main()
