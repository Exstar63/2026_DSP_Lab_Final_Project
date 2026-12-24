"""67 Meter — real-time app.

    uv run code/app.py                        # game: menu -> 15/30/60 s round -> score + leaderboard
    uv run code/app.py --free                 # free play: always scoring, no timer
    uv run code/app.py --motion-only          # gesture only (no speech needed)
    uv run code/app.py --replay data/sessions/<folder>          # replay a recorded take
    uv run code/app.py --replay <folder> --headless --out out.mp4 --fast   # offline render

Game keys: menu: 1/2/3 round length, Space/Enter start, q quit; round: Esc abort;
      results: type a name, Enter save, Esc skip.
Other keys: f fullscreen, m speech <-> motion-only, d arm lines on/off, s fake "six seven"
      event (test fusion without speech), t reload speech model/templates;
      free play only: q/Esc quit, r reset score, space pause (replay).

Speech plug-in (build_plan.md section 10): code/speech_plugin.py wraps the speech part
(speech.py: SpeechWorker + Recognizer, templates in data/templates) as
    class SpeechDetector:
        def __init__(self, fs): ...
        def feed(self, samples, t_first): ...   # called from the audio callback: only queue!
        def poll(self) -> list[SpeechEvent]: ...   # called every frame, returns new events
        def close(self): ...                        # optional
        def record_templates(self): ...             # optional, key 't'
the app feeds it the microphone and fuses its events with the motion. Without the
speech part or without templates the app runs in motion-only mode.
"""
import argparse, json, os, sys, time
from datetime import datetime

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config as C                           # noqa: E402
from pose import PoseTracker                 # noqa: E402
from motion import MotionBuffer              # noqa: E402
from scoring import Scorer                   # noqa: E402
from fusion import Fusion                    # noqa: E402
from events import SpeechEvent               # noqa: E402
from ui import UI                            # noqa: E402
from game import Game                        # noqa: E402

WIN = "67 Meter"


class SessionRecorder:
    """app --record NAME: saves what the app saw and heard in the same format as
    tools/record_session.py (video.mp4, frames.csv, track_pose.csv, audio.wav,
    meta.json), so a live run can be replayed exactly with --replay."""

    def __init__(self, name):
        from tracks import write_csv
        self.write_csv = write_csv
        self.dir = os.path.join(ROOT, "data", "sessions", f"{name}_{datetime.now():%Y%m%d_%H%M%S}")
        os.makedirs(self.dir, exist_ok=True)
        self.writer, self.t_start, self.ts, self.rows = None, None, [], []

    def add(self, frame, t, obs):
        if self.writer is None:
            h, w = frame.shape[:2]
            self.size = (w, h)
            self.t_start = t
            self.writer = cv2.VideoWriter(os.path.join(self.dir, "video.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), C.CAM_FPS, (w, h))
        self.writer.write(frame)
        self.ts.append(t - self.t_start)
        self.rows.append(obs.row(t_offset=self.t_start))

    def close(self, mic, extra):
        import soundfile as sf
        if self.writer is None:
            return
        self.writer.release()
        np.savetxt(os.path.join(self.dir, "frames.csv"), np.array(self.ts), fmt="%.6f",
                   header="t", comments="")
        self.write_csv(os.path.join(self.dir, "track_pose.csv"), self.rows)
        t_audio0, n = 0.0, 0
        if mic is not None and mic.blocks:
            a = np.concatenate([b[0] for b in mic.blocks])
            t_audio0 = mic.blocks[0][1] - self.t_start
            n = len(a)
            sf.write(os.path.join(self.dir, "audio.wav"), a, C.AUDIO_FS, subtype="FLOAT")
        ts = np.array(self.ts)
        meta = dict(name=os.path.basename(self.dir), width=self.size[0], height=self.size[1],
                    n_frames=len(ts), fps_measured=float((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 1 else 0.0,
                    tracker="pose", audio_fs=C.AUDIO_FS, audio_samples=int(n), t_audio0=float(t_audio0),
                    audio_time_source="app-median-clock", video_latency_applied=C.VIDEO_LATENCY_S,
                    duration=float(ts[-1]) if len(ts) else 0.0, recorded_by="app", **extra)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"recorded {self.dir}")


# ---------------- frame sources ----------------
class LiveSource:
    """Webcam (w300 by name). Frame time = read time - webcam delay, on perf_counter."""
    def __init__(self, cam=None):
        from devices import open_camera
        self.cap, self.name = open_camera(cam)

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        return cv2.flip(frame, 1), time.perf_counter() - C.VIDEO_LATENCY_S

    def now(self):
        return time.perf_counter()

    def close(self):
        self.cap.release()


class ReplaySource:
    """Recorded session: video.mp4 + frames.csv (+ audio.wav for the speech part).
    Uses the session's own clock (t = 0 at the start of the recording)."""
    def __init__(self, folder, realtime=True):
        self.folder, self.realtime = folder, realtime
        meta = json.load(open(os.path.join(folder, "meta.json")))
        f = os.path.join(folder, "frames.csv")
        if os.path.exists(f):
            t = np.loadtxt(f, skiprows=1, ndmin=1)
        else:                                            # very first sessions
            t = np.genfromtxt(os.path.join(folder, "hands.csv"), delimiter=",", names=True)["t"]
        self.t = t - (C.VIDEO_LATENCY_S - meta.get("video_latency_applied", 0.0))
        self.meta = meta
        self.cap = cv2.VideoCapture(os.path.join(folder, "video.mp4"))
        self.i = 0
        self.name = f"replay {os.path.basename(folder)}"
        self.paused = False
        self._wall0 = None
        self._t_cur = self.t[0]

    def read(self):
        if self.i >= len(self.t):
            return None, None
        ok, frame = self.cap.read()                      # frames are already mirrored
        if not ok:
            return None, None
        t = self.t[self.i]
        self.i += 1
        if self.realtime:                                 # pace playback to real time
            if self._wall0 is None:
                self._wall0 = time.perf_counter() - t
            wait = self._wall0 + t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        self._t_cur = t
        return frame, t

    def now(self):
        return self._t_cur

    def audio(self):
        """(samples, t of first sample) of the recorded microphone, or None."""
        p = os.path.join(self.folder, "audio.wav")
        if not os.path.exists(p):
            return None
        import soundfile as sf
        a, fs = sf.read(p, dtype="float32")
        return a, self.meta["t_audio0"]

    def close(self):
        self.cap.release()


def load_speech():
    """The speech part through speech_plugin.SpeechDetector; None if unavailable."""
    try:
        from speech_plugin import SpeechDetector
        return SpeechDetector(fs=C.AUDIO_FS)
    except ImportError as e:
        print(f"speech part not found ({e}) -> motion-only mode")
        return None
    except Exception as e:                              # speech present but broken: keep going
        print(f"WARNING: speech part failed to start ({e!r}) -> motion-only mode")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default=None, help="session folder to replay instead of the camera")
    ap.add_argument("--cam", default=None, help="camera index or name part (default w300)")
    ap.add_argument("--mic", default=None, help="mic index or name part (default w300, then laptop)")
    ap.add_argument("--motion-only", action="store_true", help="ignore speech, score the gesture only")
    ap.add_argument("--headless", action="store_true", help="no window (needs --out or just logs)")
    ap.add_argument("--out", default=None, help="write the displayed frames to this .mp4")
    ap.add_argument("--fast", action="store_true", help="replay as fast as possible")
    ap.add_argument("--free", action="store_true", help="free play: no menu / timer, always scoring")
    ap.add_argument("--auto-start", action="store_true", help="start a round right away (testing)")
    ap.add_argument("--record", default=None, metavar="NAME",
                    help="save the live session (video + audio + tracking) to data/sessions/NAME_<time>/")
    ap.add_argument("--duration", type=int, default=None,
                    help="round for --auto-start: 1 = 67/4 s, 2 = 67/2 s, 3 = 67 s")
    ap.add_argument("--rounds", default=None, metavar="T:N,...",
                    help="replay: start a round (countdown) at session time T s with length N "
                         "(1/2/3), e.g. 25.6:1,90:3 -> reproduces the rounds played live")
    args = ap.parse_args()
    sched = sorted((float(a), int(b)) for a, b in (x.split(":") for x in args.rounds.split(","))) \
        if args.rounds else []

    src = ReplaySource(args.replay, realtime=not args.fast) if args.replay else LiveSource(args.cam)
    print(f"video: {src.name}")
    tracker = PoseTracker()
    buf = MotionBuffer()
    scorer = Scorer()
    det = None if args.motion_only else load_speech()
    fusion = Fusion(buf, scorer, motion_only=det is None)
    ui = UI()
    game = None if args.free else Game()
    if game is not None and args.duration in (1, 2, 3):
        game.idx = args.duration - 1
    auto_started = False

    # ---- audio into the speech part ----
    mic = None
    replay_audio = None
    if det is not None and args.replay is None:
        from devices import resolve_mic
        from audio_io import AudioInput
        idx, mic_name = resolve_mic(args.mic)
        mic = AudioInput(idx, on_block=det.feed)
        mic.keep_all = args.record is not None
        mic.start()
        print(f"mic: {mic_name}")
    elif det is not None:
        replay_audio = src.audio()                     # fed block by block, in step with video
        a_pos = 0
    print(f"mode: {'speech + motion' if det else 'motion only'}")

    # ---- log of every outcome (for score calibration in the report) ----
    log_dir = os.path.join(ROOT, "data", "app_logs")
    os.makedirs(log_dir, exist_ok=True)
    log = open(os.path.join(log_dir, f"{datetime.now():%Y%m%d_%H%M%S}.jsonl"), "w")

    recorder = SessionRecorder(args.record) if (args.record and args.replay is None) else None
    writer = None
    if not args.headless:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, C.CAM_WIDTH, C.CAM_HEIGHT)
    full, show_skel = False, True
    fps, t_prev = 0.0, None
    frame = None

    while True:
        paused = getattr(src, "paused", False)
        if not paused or frame is None:
            frame, t = src.read()
            if frame is None:
                break
            obs = tracker.process(frame, t)
            buf.add(obs)
            if recorder is not None:
                recorder.add(frame, t, obs)
            now = src.now()
            if t_prev is not None and t > t_prev:
                fps = 0.9 * fps + 0.1 / (t - t_prev) if fps else 1 / (t - t_prev)
            t_prev = t

            # replay: feed the recorded audio up to the current time, in 20 ms blocks
            if replay_audio is not None:
                a, ta0 = replay_audio
                while a_pos < len(a) and ta0 + (a_pos + C.AUDIO_BLOCK) / C.AUDIO_FS <= now:
                    det.feed(a[a_pos:a_pos + C.AUDIO_BLOCK], ta0 + a_pos / C.AUDIO_FS)
                    a_pos += C.AUDIO_BLOCK

            # game timers (menu -> countdown -> round -> results)
            if game is not None:
                if args.auto_start and not auto_started:
                    game.start(now)
                    auto_started = True
                while sched and now >= sched[0][0] and game.state in ("menu", "result"):
                    game.idx = sched.pop(0)[1] - 1          # scheduled round (replay of a live game)
                    game.start(now)
                if game.update(now, scorer, fusion) == "round_start":
                    scorer.reset()
                    fusion.reset(now)
                    ui.reset()
                    log.write(json.dumps(dict(kind="round_start", t=now, duration=game.duration)) + "\n")
                if game.state == "result" and game.stats is not None and not getattr(game, "_logged", False):
                    log.write(json.dumps(dict(kind="round_end", t=now, **game.stats)) + "\n")
                    print(f"round over: {game.stats}")
                    game._logged = True
                elif game.state != "result":
                    game._logged = False
            scoring = game is None or game.scoring

            # speech events -> fusion -> outcomes (only while a round is running)
            if det is not None:
                for ev in det.poll():
                    log.write(json.dumps(dict(kind="speech", t=now, t0=ev.t0, t1=ev.t1,
                                              t_six=None if not np.isfinite(ev.t_six) else ev.t_six,
                                              t_seven=None if not np.isfinite(ev.t_seven) else ev.t_seven,
                                              hit=bool(ev.hit), label=getattr(ev, "label", ""))) + "\n")
                    if scoring and (game is None or game.accept_speech(ev)):
                        fusion.add_speech(ev)
                        ui.on_speech(ev)
            outcomes = []
            if scoring:
                outcomes = fusion.update(now, allow_new=game is None or game.motion_only_allowed)
            for o in outcomes:
                ui.on_outcome(o)
                rec = dict(kind=o.kind, t=o.t, text=o.text)
                if o.result is not None:
                    rec.update(total=o.result.total, points=o.result.points, combo=o.result.combo,
                           waves=None if not np.isfinite(o.result.waves) else o.result.waves,
                               motion_only=o.result.motion_only,
                               parts={k: (None if not np.isfinite(v) else v) for k, v in o.result.parts.items()})
                    print(f"[{now:8.2f}] 67! {o.result.waves:.1f} waves, {o.result.total:5.1f} -> "
                          f"+{o.result.points} (combo {o.result.combo})")
                else:
                    print(f"[{now:8.2f}] {o.kind}: {o.text}")
                if o.motion is not None:
                    rec.update(corr=o.motion.corr, f0=o.motion.f0, amp=o.motion.amp)
                log.write(json.dumps(rec) + "\n")
                log.flush()

        # ---- draw ----
        view = frame.copy()
        mf = buf.live()                                  # fast readout for the panel
        if show_skel:
            tracker.draw(view, obs)
        status = dict(mode="speech + motion" if not fusion.motion_only else "motion only",
                      speech=not fusion.motion_only, fps=fps, paused=paused)
        if mic is not None:
            status["mic_db"] = mic.level_db()
            status["audio_drops"] = mic.overflows
        status["rec"] = recorder is not None
        ui.draw(view, src.now(), mf, buf, scorer, status)
        if game is not None:
            game.draw(view, src.now(), view.shape[1] - UI.PANEL_W)

        if args.out:
            if writer is None:
                h, w = view.shape[:2]
                # replay: write at the recording's real frame rate so the clip is not sped up
                out_fps = src.meta.get("fps_measured", C.CAM_FPS) if args.replay else C.CAM_FPS
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
            writer.write(view)
        if args.headless:
            continue
        cv2.imshow(WIN, view)
        k = cv2.waitKey(1) & 0xFF
        if k == 255:                                     # no key
            continue
        if game is not None:
            consumed, action = game.key(k, src.now())
            if action == "quit":
                break
            if consumed:
                continue
        elif k in (ord("q"), 27):
            break
        if k == ord("r") and game is None:
            scorer.reset()
        elif k == ord("f"):
            full = not full
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
        elif k == ord("m") and det is not None:
            fusion.motion_only = not fusion.motion_only
        elif k == ord("d"):
            show_skel = not show_skel
        elif k == ord("s"):                              # test: pretend "six seven" was just said
            n = src.now()
            ev = SpeechEvent(t0=n - 1.0, t1=n - 0.3, hit=True, label="test key")
            fusion.add_speech(ev)
        elif k == ord(" ") and args.replay and game is None:
            src.paused = not src.paused
        elif k == ord("t") and det is not None and hasattr(det, "record_templates"):
            det.record_templates()

    # ---- clean up ----
    print(f"total {scorer.total_points} points, {scorer.count} x 67, best combo {scorer.best_combo}")
    if mic is not None:
        print(f"audio drops (input overflows): {mic.overflows}")
    if recorder is not None:
        recorder.close(mic, dict(mic=str(args.mic), audio_drops=mic.overflows if mic else 0))
    log.close()
    if writer is not None:
        writer.release()
    if mic is not None:
        mic.stop()
    if det is not None and hasattr(det, "close"):
        det.close()
    tracker.close()
    src.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
