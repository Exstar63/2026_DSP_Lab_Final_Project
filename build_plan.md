# 67 Meter — Build Plan (v1, 2026-12-18)

Team 08: 曹嵎榿 (A), 莊澤浩 (B). **Current status + remaining work: §10** (video side + app done 12/18; speech plug-in contract in §10). Proposal: `report/main.tex`. TA feedback: `group08.pdf`.

## 0. Deadlines

| Date | What | Weight |
|---|---|---|
| Mon 12/21 | Live demo, Delta 209 (peers + professor) | 60 % |
| Thu 12/24 | Report (≤ 8 pages, 4–6 is good) + 5-min video (.mp4, < 60 MB, 720p30) | 40 % (no video → report = 0) |

Rule: **a working demo by Saturday night**. Everything after that is tuning, polish and evaluation.

## 1. Scope

**Must have (demo):**
- Live mirrored webcam view, both wrists tracked (**MediaPipe Pose**, switched from Hands on 12/18, see §2)
- Motion: anti-phase check + waving frequency + amplitude
- Speech: VAD → MFCC → DTW hit on "six seven"
- Fusion: a 67 counts only if gesture + speech line up in time
- Score + combo on screen, live y_L / y_R plot, corr and Hz readout
- Failure cases shown on purpose (hands together; speech without moving)

**Should have:** sync bonus (word onsets vs hand peaks), one hit effect (Lab 5 swirl warp or flash), recording mode for the test set.

**Cut unless time is left:** palm-up check (TA: fragile from the front, so demote it to a soft bonus or drop it), Griffin-Lim robot voice, seam-carving face, two-player, beat mode.

## 2. TA feedback → design changes

| TA point | Change |
|---|---|
| No shoulders in MediaPipe Hands | **Switched to MediaPipe Pose** (wrists lm 15/16, sorted by screen x) → amplitude normalised by **shoulder width** (lm 11–12). Reason: Hands lost the blurred moving hand (both found 1 % / 15 % of frames in our first two takes); Pose kept 100 %, corr −0.95 / −0.96. Pose smoothing lag 4–8 ms → kept on. Hands = report comparison |
| Palm-up check fragile | Not a gate. Optional soft bonus only |
| Skin baseline grabs the face | Mask out the face box (Haar cascade) + AND with a frame-difference motion mask. Baseline is offline only (report) |
| 2 s @ 30 Hz → 0.5 Hz FFT bins | Hann window + zero-pad to 512 points (0.06 Hz), parabolic peak interpolation; autocorrelation as a cross-check |
| Causal band-pass lag | `sosfiltfilt` (zero-phase) on each 2 s window |
| /ks/+/s/ merge, centroid spikes | Word onsets from **DTW path**: hand-label six/seven onsets in each template once, map them through the warping path. Centroid onsets kept as the comparison (report) |
| Single-speaker templates | Templates from both of us (+ 1–2 friends), CMVN per utterance, min distance over templates |
| Composite score calibration | Small set of deliberately varied takes; check the score ranking against our own ranking (report) |

## 3. Architecture (real-time)

```
Thread V (main): cv2 capture → MediaPipe → (t, yL, yR, palm) → MotionBuffer
                 every 0.25 s: resample to uniform 30 Hz → filtfilt → corr, f0, RMS, peaks
                 draw UI
Thread A (callback): sounddevice InputStream 16 kHz → ring buffer with timestamps
Thread A2 (worker): every 50 ms: VAD on new frames; on segment end →
                 MFCC + CMVN → DTW vs templates → SpeechEvent(t0, t1, t_six, t_seven, dist)
Fusion (main):   on SpeechEvent: take the motion window covering [t0-0.5, t1+0.5]
                 → pass/fail + sub-scores → Score / combo state machine → effect
```
- One clock for everything: `time.perf_counter()`. Webcam delay measured with claps (`tools/check_sync.py`): video ≈ 45–60 ms behind audio → `config.VIDEO_LATENCY_S = 0.060` subtracted from frame times. Audio time = block arrival time minus buffer latency (`inputBufferAdcTime` if available).
- **Webcam fps is not constant** (drops in dim light), so always resample motion on timestamps (`np.interp`) before filtering.
- Image y grows downwards → use `y = -(landmark.y)`.

## 4. Parameters (starting values, tune on recordings)

| Block | Value |
|---|---|
| Motion window / hop | 2.0 s / 0.25 s (try 3 s if the frequency is unstable) |
| Band-pass | Butterworth order 2 SOS, 1.0–5.0 Hz, `sosfiltfilt` |
| Pass rule | corr(yL, yR) < −0.6, f0 in 1.5–5 Hz, RMS/palm > 0.3 |
| Audio | 16 kHz mono, 25 ms / 10 ms, 26 Mel bands, 13 MFCC (Lab 9 code), CMVN |
| VAD | noise floor from the first 1 s; threshold floor + 10 dB, hangover 200 ms, segment 0.3–1.5 s |
| DTW | Sakoe-Chiba band 25 %, distance / path length, threshold from ROC on recordings |
| Fusion window | ±0.5 s |

## 5. Repo layout

```
final/
  build_plan.md  internal.md  report/
  code/
    app.py            # real-time main loop (V + fusion + UI)
    config.py         # all parameters from §4
    tracks.py         # TrackObs + CSV I/O shared by all trackers
    pose.py           # MediaPipe Pose (main) → wrist heights yL, yR, shoulder width
    hands.py          # MediaPipe Hands (comparison only) → palm heights, palm size
    motion.py         # MotionBuffer, resample, filtfilt, corr, f0, peaks   (pure functions, testable offline)
    audio_stream.py   # sounddevice ring buffer + timestamps
    vad.py  mfcc.py  dtw.py   # mfcc.py adapted from Lab 9
    speech.py         # segment → SpeechEvent (DTW + onset mapping)
    fusion.py  scoring.py  ui.py  effects.py
    skin_baseline.py  # offline comparison only
  tools/
    record_session.py # video.mp4 + frames.csv + track_pose.csv + audio.wav + meta.json; --mic, --list-mics
    track_offline.py  # run pose / hands / pose --no-smooth on a session's video
    plot_session.py   # heights, filtered, sliding corr (+ --compare tracker), spectrogram
    record_templates.py  label_onsets.py   # speech templates + onset labels
    speech_eval.py  speech_live.py        # threshold ROC / session events; live hit printout
    make_results.py   # all report figures + metrics.txt from data/test
  data/templates/  data/test/   (git-ignore large files)
  results/
```
Rule: `motion.py`, `speech.py`, `fusion.py`, `scoring.py` take arrays, not devices, so the **same code runs live and offline** on recordings (report numbers come from the offline runs).

## 6. Who does what

| | A (曹嵎榿) | B (莊澤浩) |
|---|---|---|
| Core | env, `record_session.py`, hands + motion, app loop, fusion, UI | audio stream, VAD, MFCC (Lab 9), DTW, templates + onset labels, speech events |
| Report | Method: video/motion/fusion; experiments 3, 5, 6 | Method: speech; experiments 1, 2, 4 |
| Shared | test-set recording, rehearsal, video | |

Interface agreed up front: `SpeechEvent(t0, t1, t_six, t_seven, dist, hit)` and `MotionFeatures(t_center, corr, f0, amp, peaksL, peaksR, ok)`.

## 7. Timeline

**Fri 12/18 (tonight)**
- [x] Environment: uv project in `final/` (`pyproject.toml` + `uv.lock`), **Python 3.11** (mediapipe has no Windows wheel for 3.8), `mediapipe==0.10.21` (last with bundled model + `mp.solutions.hands`), numpy < 2 → `uv sync`
- [x] `code/config.py`, `code/hands.py`, `code/motion.py`, `tools/record_session.py`, `tools/plot_session.py` (tested on a synthetic session: f0 2.50 Hz, corr −0.97…−1.00 anti-phase → +1.00 in phase)
- [ ] A: `record_session.py` + `hands.py`; plot yL/yR from a 10 s take → see anti-phase by eye
- [ ] B: `record_templates.py`; 5 takes × 2 people of "six seven" + negatives ("sixty", "seventy", "seven six", random talk)

**Sat 12/19 — MVP**
- [ ] A: `motion.py` live (corr/f0/amp readout on screen)
- [ ] B: VAD + MFCC + DTW live, prints hits with distances
- [ ] Evening: `fusion.py` + basic score + combo → **end-to-end demo works**
- [ ] Record the test set (both of us): 10 correct 67s, 5 each distractor (hands together, one hand, random waving, speech only, motion only, wrong words)

**Sun 12/20 — robust + polish**
- [ ] Tune thresholds on the test set (DTW ROC, corr threshold)
- [ ] Onset mapping via DTW path + sync bonus
- [ ] UI: live plots, big score, combo, 1 effect; "re-record templates" key for on-site setup
- [ ] Noise rehearsal (music/talk in the background); decide on headset mic
- [ ] Record raw footage for the 5-min video during rehearsal
- [ ] **Code freeze 22:00**, tag `demo-v1`

**Mon 12/21 — demo**
- [ ] Bring headset mic, a desk lamp if the room is dark; re-record templates on site; keep a backup recording to play if live fails

**Tue 12/22 – Thu 12/24 — evaluation + report + video**
- [ ] `make_results.py` on `data/test` (experiments below) → `results/` + `metrics.txt`
- [ ] Report ≤ 8 pages (rewrite the proposal into the final report format from eeclass)
- [ ] Edit + upload the 5-min video

## 8. Report experiments (all offline, from recordings)

1. Detection: precision / recall + confusion matrix (67 vs each distractor)
2. DTW threshold sweep → ROC, chosen operating point; single- vs multi-speaker templates, with/without CMVN
3. Band-pass cutoffs and window length vs corr separation (67 vs hands-together)
4. Onset accuracy: DTW-path vs centroid/energy onsets against hand labels (TA extension 1)
5. Tracking: Pose vs Hands vs skin baseline (both-found rate, corr on the same takes, ms/frame) — first numbers: Hands 1 % / 15 % both found, corr −0.35 / −0.57; Pose 100 %, −0.95 / −0.96
6. A/V sync (clap test, 6 claps: +45 ± 8 ms motion peak, contact 60–80 ms → 60 ms correction) + latency (end of gesture → score shown) + score calibration on varied takes (TA extension 2)

## 9. Open items
- [ ] Final report format file from eeclass → put it in `final/`
- [ ] Video upload deadline (assume 12/24 with the report)

## 10. Status & remaining work (updated 12/18 21:00)

### Done (video side + infrastructure)
- uv env (Python 3.11, mediapipe 0.10.21, cv2-enumerate-cameras) → `uv sync`
- Devices by name (`code/devices.py`): camera w300 → index 0; mic w300 → laptop "Microphone Array". `--list-devices` shows the choice
- Tracking: **MediaPipe Pose** wrists (`code/pose.py`), shoulder-width scale; Hands kept for comparison
- Motion DSP functions (`code/motion.py`): resample on timestamps, zero-phase band-pass, corr, f0 (zero-pad + parabolic), sliding corr — validated offline (corr −0.94…−0.96, 100 % windows pass on 4 real takes)
- Recorder / offline tracker / plots / A-V sync check (`tools/`); webcam delay 60 ms corrected

### Done (speech side, 12/18 night) — code written and tested offline on synthetic data; needs real templates
- `code/mfcc.py` (Lab 9 port: pre-emphasis 0.95, 25 ms Hamming / 10 ms hop, 512-pt FFT, 26 Mel 60–8000 Hz, 13 MFCC + CMVN; `config.USE_CMVN` switch for exp. 2)
- `code/vad.py` `StreamingVAD`: 10 ms energy + ZCR, floor = median of first 1 s (+ slow update in silence), speech if > floor + 10 dB or (ZCR > 0.25 and > floor + 3 dB), hangover 200 ms, pad 50 ms, 0.3–1.5 s (longer speech split at the quietest frame of the second half → "six seven six seven" gives one segment per phrase). Same class live (block by block) and offline (`vad.segments`) → identical segments
- `code/dtw.py`: steps (1,0)/(0,1)/(1,1), Sakoe-Chiba 25 %, cost / path length, backtracked path, `map_frame()` for onsets. ~4 ms per template pair
- `code/speech.py`: `load_templates()`, `Recognizer.recognize()` → `SpeechEvent(t0, t1, t_six, t_seven, dist, hit, dist_neg, best, level_db, pitch_st)`; hit = nearest six_seven distance < `DTW_THRESHOLD` **and** nearer than every negative template; onsets = labelled template onsets mapped through the DTW path of the 3 nearest six_seven templates (median). `detect_events()` offline, `SpeechWorker` thread live
- `code/audio_stream.py` `AudioStream`: sounddevice ring buffer, `read_new()` → (samples, perf_counter time of the first one; ADC time if the driver gives it, else callback − block − latency)
- Tools: `record_templates.py` (S1), `label_onsets.py` (S2), `speech_eval.py` (S7: leave-one-out ROC → suggested threshold; `--cross-speaker`, `--no-cmvn`; `--session <folder>` → events + `plot_speech.png`), `speech_live.py` (prints live hits, distances, lag)
- Use in `app.py` (A):
  ```python
  from audio_stream import AudioStream
  from speech import SpeechWorker
  stream = AudioStream().start(); speech = SpeechWorker(stream); speech.start()
  ...  # every frame:
  for ev in speech.get_events():          # SpeechEvent, times on perf_counter
      if ev.hit: fusion.on_speech(ev)     # motion window [ev.t0 - 0.5, ev.t1 + 0.5]
  # key 't': run record_templates.py, then speech.reload_templates()
  ```
- To do with the mic (B, Sat morning): `record_templates.py --speaker <name>` for both of us → `label_onsets.py` → `speech_eval.py` → copy the suggested threshold into `config.DTW_THRESHOLD` (placeholder 3.5) → `speech_live.py` check. Check the w300 tone comb in `plot_speech.png`; if it hurts, raise `MEL_FMIN` / add a notch

### Speech v2 (12/18 21:30): word classifier trained on Speech Commands v0.02 (main), DTW kept as baseline
- Why: DTW only knows our ~10 templates; Speech Commands has ~3.9k "six" and ~4.0k "seven" from >2k speakers. Our recordings only have "six seven" as one phrase, so the classifier spots the two words and a rule joins them: "six" window, then a "seven" window 0.15–1.2 s later (`config.KWS_GAP_S`) → hit. "seven six", "six" alone, "seven" alone do not pass
- `tools/get_speech_commands.py`: streams the 2.3 GB archive, keeps all six/seven, 600 clips of each other word, `_background_noise_` → `data/speech_commands/` (~0.6 GB, git-ignored)
- `tools/train_kws.py` → `models/kws.joblib` (commit it, so A does not need the dataset) + `results/kws_metrics.txt`, `results/kws_test.png`
  - classes six / seven / other (33 other words × 200 + our sixty / seventy / seven six / ... recordings) / noise
  - features: Lab 9 MFCC of 0.8 s around the word (78 × 13 = 1014), StandardScaler, MLP 256-128 (scikit-learn)
  - noise augmentation (demo room is not quiet): 2 copies per clip, shift ±0.12 s, gain ±10 dB, 85 % with noise at SNR 0–20 dB from `_background_noise_` + our room noise `data/noise/*.wav`; 50 % with another word right before / after (live, six and seven share a window)
  - our own "six seven" templates are cut at the labelled onsets into extra six / seven clips (×5)
  - test: Speech Commands testing_list speakers (never trained on) at clean / 20 / 10 / 5 / 0 dB with held-out noise → accuracy-vs-SNR curve + confusion matrix (report experiment 2b); phrase hit rate on our own recordings (`--no-own` for an honest number)
- `code/kws.py` `KWSRecognizer`: sliding 0.8 s windows every 0.1 s over segment ± 0.4 s context; onsets = first loud / hissy frame before the winning window centre. Same `SpeechEvent`; `dist` = 1 − min(p_six, p_seven)
- `config.SPEECH_METHOD = "kws"` (falls back to DTW if the model file is missing); `speech_live.py --method dtw` / `speech_eval.py --session … --method dtw` for the comparison
- Live worker now waits for the 0.4 s of audio after a segment before deciding → identical to offline, event ~0.25 s later than before
- Tested here only on synthetic data (no dataset download possible in the cloud sandbox) → real numbers come from the laptop run
- Friends' recordings (12/18 21:40): `tools/import_recordings.py` turns `data/raw/<speaker>_<label>.mp3` (or `data/raw/<speaker>/<label>.mp3`, m4a via ffmpeg) into `data/templates/<speaker>/<label>_<nn>.wav` + json: mono 16 kHz, peak −6 dBFS, split into takes with the VAD (1 s of a typical pause put in front for the floor; gaps < 0.35 s merged), auto onsets → check with `label_onsets.py`. `noise` files go to `data/noise/`. `--dry-run` first, `--replace` to re-import. Raw files are git-ignored
- `train_kws.py --holdout <spk> ...`: those speakers are not trained on, the phrase test runs only on them → honest hit / false-hit rates for the report
- VAD: hiss rule now needs floor + 6 dB (3 dB let hissy room noise through), floor ≥ −75 dB (phone apps gate silence to digital zero)

### Remaining

| # | Item | Owner | Needed for | Notes |
|---|---|---|---|---|
| S1 | `record_templates.py`: record N takes of "six seven" + negatives ("sixty", "seventy", "seven six", other talk) to `data/templates/` | B | demo | reuse `devices.resolve_mic()`; 16 kHz |
| S2 | `label_onsets.py`: mark "six" / "seven" onsets in each template once (click on spectrogram or auto from /s/ peaks + check) | B | sync bonus | stored next to the template (json) |
| S3 | `vad.py`: energy (+ZCR) speech segments, noise floor from first 1 s, hangover 200 ms, 0.3–1.5 s | B | demo | |
| S4 | `mfcc.py`: port Lab 9 MFCC (25 ms / 10 ms, 26 Mel, 13 coeffs) + CMVN per utterance | B | demo | check the w300 tone comb (2.4–4.8 kHz) does not hurt; notch / spectral subtraction if it does |
| S5 | `dtw.py`: DTW with Sakoe-Chiba band, path-length-normalised distance, returns path | B | demo | min over templates of both speakers |
| S6 | `speech.py`: streaming worker → `SpeechEvent(t0, t1, t_six, t_seven, dist, hit)` on the perf_counter clock; onsets mapped through the DTW path | B | demo | audio time = `t_audio0` logic in `record_session.py` |
| S7 | DTW threshold from recordings (hits vs negatives) | B | demo | ROC later for report |
| M1 ✅ | `MotionBuffer` → `MotionFeatures` every 0.25 s (`code/motion.py`) | A | demo | 92–100 % windows pass on 4 real takes; distractors fail with the right reason; < 1.3 ms/frame |
| M2 ✅ | `code/app.py`: live (w300) or `--replay <session>`; audio → speech plug-in; `--motion-only`; `--headless --out x.mp4 --fast`; logs every outcome to `data/app_logs/*.jsonl` | A | demo | replay of a 15 s take runs in real time on the VM CPU incl. Pose + UI |
| M3 ✅ | `code/ui.py`: score, combo, gesture status / reason, corr / BPM / amplitude bars, last-67 breakdown, band-passed wrist plot with 6/7 + hit markers, "67!" banner, mic meter | A | demo | |
| M4 ✅ | (+ waves per "six seven", see update below) `code/fusion.py` + `code/scoring.py`: utterance ± 0.5 s window, hit / miss reasons / hint; 7 sub-scores (ranges in `config.py`); rhythm = stroke-period CV; sync = onset-to-wrist-top error vs a quarter period; combo multiplier | A | demo | tested with a stand-in /s/-burst detector on test67c_array: 11 × 67, scores 63–84 |
| M5 ✅ | Keys: q quit, r reset, f fullscreen, m speech↔motion-only, d arms on/off, s fake speech event, space pause (replay), t → `det.record_templates()` | A | demo | |
| M6 | One hit effect (flash / swirl warp) | A | nice | only if time (banner pop-in + border flash exist) |
| M7 ✅ | Game mode (`code/game.py`, default in `app.py`): menu (1/2/3 = 15/30/60 s, Space start, top-5 board) → 3-2-1-GO → timed round (timer red ≤ 5 s) → TIME'S UP + 1.5 s grace for phrases started in time → results (score, 67s, best combo, avg waves, best 67, rank) → name entry → `data/leaderboard.json` (git-ignored). `--free` = old free play | A | demo | tested on replay with a 10 s round |
| E1 | Record test set (both of us): 10 good 67s + distractors (hands together, one hand, random waving, speech only, motion only, wrong words) | A+B | report | `record_session.py --name <label>` |
| E2 | `make_results.py`: the 6 experiments of §8 → `results/` + `metrics.txt` | A+B | report | Hands-vs-Pose + sync numbers already measured |
| E3 | Skin-segmentation baseline (face mask + motion mask), offline only | A | report | optional, comparison only |
| D1 | Rehearsal with background noise, code freeze Sun 22:00, tag `demo-v1`, backup video | A+B | demo | bring the w300; run `check_sync.py` once on site |
| R1 | Final report ≤ 8 pages (eeclass final format — file still needed in `final/`) | A+B | 12/24 | rewrite proposal sections into results |
| R2 | 5-min video (.mp4 < 60 MB, 720p30) | A+B | 12/24 | record demo footage during rehearsal |

### Update 12/18 evening
- **Waves per "six seven"** (M4b ✅): hand periods counted from the instantaneous phase of yL − yR (Hilbert transform, `motion.wave_cycles`) over one speech cycle (previous "six" → this "six", ≤ 2 s; first of a chain: 1 s around the utterance). **Pass ≥ 1.5**, score 1.5 → 40, 2 → 70, 3+ → 100 ("BEST!"); replaces the plain Hz speed score. Natural pace in our takes: 1.6–1.8.
- **Speech part merged** (B, commit 0519552). `code/speech_plugin.py` (A) adapts `SpeechWorker` to the app: the app's mic / replay audio → `FeedStream.read_new()` → worker → `poll()`. `speech.py` unchanged. No templates in `data/templates` → app says so and runs motion-only.
- End-to-end replay test (temporary templates cut from the w300 take, tested on the laptop-array take): 6 × 67, 1 rejected for 1.49 waves, 1 "wrong words", hints in the pause.
- **For B — continuous chanting:** the VAD merges ~1.5 phrases into one segment (0.8–1.5 s) when "six seven" is repeated without pauses → one event per ~1.3 s instead of per phrase, missed phrases, waves too high (2.0–2.7 instead of ~1.7). Suggest splitting segments at each "six" onset (fricative run after a gap) or keyword-spotting the template inside longer segments.
- `config.py` merge conflict (fusion/scoring block vs speech block) resolved by keeping both.

### Status check (12/18 21:45)
| Area | State |
|---|---|
| Video / motion / app (A) | ✅ First **live** run on the laptop (12/18 21:23, motion-only, 84 s): 33 × 67, corr −0.85…−0.96, f0 2.1–2.5 Hz, totals 69–90. Waves per "six seven" added after that run (pass ≥ 1.5) |
| Speech code (B) | ✅ DTW (`speech.Recognizer`) + KWS classifier (`kws.py`, `speech.make_recognizer()`, `SPEECH_METHOD = "kws"`); app connects through `speech_plugin.py` (fixed 21:45 to use `make_recognizer()`) |
| Speech data | ❌ `models/kws.joblib` and `data/templates/` are not in the repo yet → the app falls back to motion-only on A's laptop. B: commit the model (+ a few templates as DTW fallback) |
| Continuous chanting | ⚠️ one event per VAD segment; chanting without pauses merges ~1.5 phrases per segment (see update above). With KWS, emitting one event per "six → seven" pair found inside a segment would fix it |
| First full live test (camera + w300 mic + KWS) | ⏳ after the model is pulled |
| E1 test set, E2 `make_results.py`, report, video | ⏳ |

### Interfaces (in `code/events.py`)
```python
SpeechEvent(t0, t1, t_six=nan, t_seven=nan, dist=nan, hit=False, level_db=nan, label="")
MotionFeatures(t_center, t0, t1, corr, f0, sharp, ampL, ampR, both_frac, peaksL, peaksR, ok, reason)
```
All times in seconds on the `time.perf_counter()` clock (video times already corrected by 60 ms).

### Speech plug-in contract (for B) — `code/speech.py`
```python
from events import SpeechEvent

class SpeechDetector:
    def __init__(self, fs): ...                   # fs = 16000
    def feed(self, samples, t_first): ...         # float32 block (20 ms) + time of its first sample.
                                                  # Called from the audio callback: only queue it!
    def poll(self) -> list[SpeechEvent]: ...      # called every video frame; return NEW events only
    def close(self): ...                          # optional
    def record_templates(self): ...               # optional, key 't' in the app
```
- The app owns the microphone (`code/audio_io.py`, w300 → laptop array) and the clock; `t_first` is already on the shared clock.
- Do the heavy work (VAD, MFCC, DTW) in your own worker thread; `poll()` just hands over finished events.
- Fill `t_six` / `t_seven` (onsets) for the sync score, `level_db` for the energy score, and set `config.SPEECH_DIST_RANGE = (perfect, threshold)` so pronunciation is graded instead of 100 for every hit.
- Test without a camera: `uv run code/app.py --replay data/sessions/test67c_array_20261218_202904` feeds the recorded audio through your detector in step with the video.
