"""Record one synchronised session: mirrored video + body/hand tracking + microphone.

Usage (from final/):
    uv run tools/record_session.py --list-devices               # cameras + mics, '>' = auto choice
    uv run tools/record_session.py --name good67 --seconds 15   # Pose, w300 camera + w300 mic
    uv run tools/record_session.py --name good67 --mic "Microphone Array"   # other mic (name part or index)
Keys: q = stop early.

Output folder data/sessions/<name>_<YYYYmmdd_HHMMSS>/
    video.mp4         mirrored camera frames (nominal fps; real frame times in frames.csv)
    frames.csv        t of every frame (s from start)
    track_<tracker>.csv  t, yL, yR, xL, xR, scale, visL, visR (see code/tracks.py)
    audio.wav         16 kHz mono float
    meta.json         sizes, measured fps, mic name, audio start time, latency
Other trackers can be run later on video.mp4 with tools/track_offline.py.
All times share one clock (time.perf_counter), t = 0 at the start of recording.
"""
import argparse, json, os, sys, time
from datetime import datetime

import numpy as np
import cv2
import sounddevice as sd
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import config as C                      # noqa: E402
from pose import make_tracker           # noqa: E402
from devices import open_camera, resolve_mic, list_devices   # noqa: E402
from tracks import write_csv            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="session", help="label, e.g. good67 / together / speech_only")
    ap.add_argument("--seconds", type=float, default=15.0, help="recording length (s)")
    ap.add_argument("--countdown", type=float, default=3.0, help="countdown before recording (s)")
    ap.add_argument("--cam", default=None,
                    help="camera index or name part (default: config.CAM_PREFER = w300, then index 0)")
    ap.add_argument("--mic", default=None,
                    help="mic index or name part (default: config.MIC_PREFER = w300, then laptop array)")
    ap.add_argument("--list-devices", "--list-mics", action="store_true",
                    help="list cameras + microphones and exit")
    ap.add_argument("--tracker", default=C.TRACKER, choices=["pose", "hands", "none"],
                    help="live tracker (saved as track_<tracker>.csv)")
    args = ap.parse_args()
    if args.list_devices:
        list_devices()
        return

    out = os.path.join(ROOT, "data", "sessions",
                       f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out, exist_ok=True)

    cap, cam_name = open_camera(args.cam)
    print(f"camera: {cam_name}")
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera gives no frames")
    H, W = frame.shape[:2]
    tracker = None if args.tracker == "none" else make_tracker(args.tracker)

    # ---- audio: callback stores each block with its arrival time ----
    mic, mic_name = resolve_mic(args.mic)
    blocks = []  # (samples, t_callback, t_adc)
    def cb(indata, frames, time_info, status):
        blocks.append((indata[:, 0].copy(), time.perf_counter(), time_info.inputBufferAdcTime))
    stream = sd.InputStream(device=mic, samplerate=C.AUDIO_FS, channels=1,
                            blocksize=C.AUDIO_BLOCK, dtype="float32", callback=cb)
    stream.start()
    clock_offset = time.perf_counter() - stream.time   # maps PortAudio time -> perf_counter
    print(f"mic: {mic_name}")

    def level_db():
        """Level of the last ~0.3 s of audio (dBFS), for the on-screen meter."""
        if not blocks:
            return -120.0
        x = np.concatenate([b[0] for b in blocks[-15:]])
        return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)

    def overlay_mic(img):
        db = level_db()
        bar = int(np.clip((db + 80) / 80, 0, 1) * 200)     # -80..0 dBFS -> 0..200 px
        cv2.rectangle(img, (W - 230, 20), (W - 30, 40), (80, 80, 80), 1)
        cv2.rectangle(img, (W - 230, 20), (W - 230 + bar, 40), (0, 200, 0), -1)
        cv2.putText(img, f"mic {db:5.1f} dB", (W - 230, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 200, 0), 2)

    # ---- countdown with live preview ----
    t_cd = time.perf_counter()
    while time.perf_counter() - t_cd < args.countdown:
        ok, frame = cap.read()
        frame = cv2.flip(frame, 1)                      # mirror (selfie view)
        left = args.countdown - (time.perf_counter() - t_cd)
        cv2.putText(frame, f"{left:.0f}", (W // 2 - 40, H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    4, (0, 255, 255), 8)
        overlay_mic(frame)
        cv2.imshow("record", frame)
        cv2.waitKey(1)

    # ---- recording ----
    writer = cv2.VideoWriter(os.path.join(out, "video.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), C.CAM_FPS, (W, H))
    rows, ts = [], []
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        t = time.perf_counter() - C.VIDEO_LATENCY_S      # exposure time = read time - webcam delay
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        writer.write(frame)                              # save the clean frame (no overlay)
        ts.append(t - t_start)
        if tracker is not None:
            obs = tracker.process(frame, t)
            rows.append(obs.row(t_offset=t_start))
            tracker.draw(frame, obs)
        el = t - t_start
        fps = (len(ts) - 1) / el if el > 0 else 0
        cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)  # red REC dot
        cv2.putText(frame, f"REC {el:4.1f}/{args.seconds:.0f} s  {fps:4.1f} fps", (50, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        overlay_mic(frame)
        cv2.imshow("record", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q") or el >= args.seconds:
            break
    t_end = time.perf_counter()

    stream.stop(); stream.close()
    writer.release(); cap.release(); cv2.destroyAllWindows()
    if tracker is not None:
        tracker.close()

    # ---- audio timing: estimate the time of the first kept sample ----
    keep = [b for b in blocks if t_start <= b[1] <= t_end + 0.1]
    audio = np.concatenate([b[0] for b in keep]) if keep else np.zeros(0, np.float32)
    n_cum = np.cumsum([0] + [len(b[0]) for b in keep[:-1]])        # first-sample index of each block
    adc = np.array([b[2] for b in keep]) if keep else np.zeros(0)
    if len(adc) and np.all(adc > 0):
        t_blk = adc + clock_offset                                   # driver ADC times -> perf clock
        src = "adc"
    else:
        # fallback: block start = callback time - block length - input latency
        t_blk = np.array([b[1] for b in keep]) - np.array([len(b[0]) for b in keep]) / C.AUDIO_FS \
                - stream.latency
        src = "callback-latency"
    # median over blocks removes callback jitter: t_first = t_blk - n_cum / fs
    t_audio0 = float(np.median(t_blk - n_cum / C.AUDIO_FS) - t_start) if len(keep) else 0.0

    # ---- save ----
    sf.write(os.path.join(out, "audio.wav"), audio, C.AUDIO_FS, subtype="FLOAT")
    np.savetxt(os.path.join(out, "frames.csv"), np.array(ts), fmt="%.6f", header="t", comments="")
    if tracker is not None:
        write_csv(os.path.join(out, f"track_{args.tracker}.csv"), rows)
    ts = np.array(ts)
    peak_db = 20 * np.log10(np.abs(audio).max() + 1e-9) if len(audio) else -120.0
    meta = dict(name=args.name, width=W, height=H, n_frames=len(ts),
                fps_measured=float((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 1 else 0.0,
                tracker=args.tracker, camera=cam_name, mic=mic_name, audio_fs=C.AUDIO_FS,
                audio_samples=int(len(audio)), audio_peak_db=float(peak_db),
                t_audio0=t_audio0, audio_time_source=src, input_latency=float(stream.latency),
                video_latency_applied=C.VIDEO_LATENCY_S,
                duration=float(t_end - t_start))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    both = np.mean([not (np.isnan(r[1]) or np.isnan(r[2])) for r in rows]) if rows else 0
    print(f"saved {out}\n  {len(ts)} frames, {meta['fps_measured']:.1f} fps, "
          f"both wrists {100 * both:.0f} % ({args.tracker}), audio {len(audio) / C.AUDIO_FS:.1f} s, "
          f"peak {peak_db:.1f} dBFS (start {t_audio0 * 1000:+.0f} ms, {src})")
    if peak_db < -60:
        print("  WARNING: audio is almost silent -> wrong mic? run with --list-devices")
    print(f"next: uv run tools/plot_session.py \"{out}\"")


if __name__ == "__main__":
    main()
