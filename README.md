# 67 Meter

Real-time audio-visual detector and game for the "67" meme: say **"six seven"** while both
hands bounce up and down in opposite phase. A webcam tracks the wrists, a microphone listens
for the phrase, and a 67 counts only when the words, the gesture and the timing all match.

EE3662 Digital Signal Processing Lab, Fall 2026, National Tsing Hua University — Team 08
(曹嵎榿 113061234, 莊澤浩 113061226).

![The app during the live demo](report/final/fig_ui.jpg)

## How it works

```
webcam → MediaPipe Pose → wrist heights → resample 30 Hz → band-pass 1–5 Hz → corr / f0 / amplitude / waves ┐
                                                                                                            ├→ fusion → score → game
mic 16 kHz → 0.8 s windows every 50 ms → MFCC → MLP (six / seven / other / noise) → words → "six seven" ────┘
```

- **Gesture.** MediaPipe Pose gives both wrists; their heights (in shoulder widths) are
  resampled on their timestamps and band-passed with a zero-phase filter. The gesture passes
  when the two hands are anti-correlated (corr < −0.6), wave at 1.2–5 Hz and move at least
  0.15 shoulder widths. The number of hand periods per phrase comes from the Hilbert phase of
  yL − yR (at least 1.5 needed).
- **Speech.** A small MLP on MFCC features (as in Lab 9) classifies a 0.8 s window every
  50 ms. Runs of "six" followed by "seven" 0.05–0.65 s later form a phrase; phrases must be
  louder than the room noise.
- **Fusion and scoring.** Phrase + gesture + enough waves = one 67, scored 0–100 from seven
  sub-scores (anti-phase, waves, amplitude, rhythm, pronunciation, loudness, voice–hand sync),
  with a combo multiplier.
- **Sync.** Audio and video share one clock; the webcam's 60 ms delay was measured with a
  clap test.

Details and measurements are in the report: [`report/final/main.pdf`](report/final/main.pdf).

## Setup

Windows or Linux, Python 3.11 (MediaPipe 0.10.21 has no wheels for newer versions),
[uv](https://docs.astral.sh/uv/):

```
uv sync
```

The app looks for a camera and microphone named `w300` and falls back to the laptop's
built-in ones (`CAM_PREFER` / `MIC_PREFER` in `code/config.py`). The trained speech model
`models/kws.joblib` is included.

## Run

```
uv run code/app.py                  # game: menu -> 67/4, 67/2 or 67 s round -> score + leaderboard
uv run code/app.py --free           # free play: always scoring, no timer
uv run code/app.py --motion-only    # gesture only, no speech
uv run code/app.py --record NAME    # also save the session to data/sessions/NAME_<time>/
uv run code/app.py --replay data/sessions/<session>    # replay a recorded session
```

| Keys | |
|---|---|
| Menu | `1` `2` `3` round length, `Space`/`Enter` start, `q` quit |
| Round | `Esc` abort |
| Results | type a name, `Enter` save, `Esc` skip |
| Any time | `f` fullscreen, `m` speech ↔ motion only, `d` arm lines, `s` fake "six seven" (test) |

If the room is noisy or quiet, adjust `KWS_HIT_MIN_SNR_DB` in `code/config.py` (how much
louder than the background a phrase must be; default 6 dB).

## Train the speech model

```
uv run tools/get_speech_commands.py                          # once: Speech Commands v0.02 -> data/speech_commands/
uv run tools/record_templates.py --speaker NAME              # own "six seven" + negative words
uv run tools/record_templates.py --speaker room --noise-only --noise-s 30   # room noise
uv run tools/train_kws.py                                    # -> models/kws.joblib, results/kws_metrics.txt
```

## Experiments, figures and videos

```
uv run tools/make_results.py                     # experiments A–G -> results/*.png/.pdf + results/metrics.txt
uv run tools/render_clip.py data/sessions/<session> --game   # recorded session -> mp4 with UI and sound
uv run tools/compress_video.py video.mp4         # fit a video into 48 MB at 1280x720
```

`make_results.py` needs the recorded sessions in `data/sessions/`, which are not in the
repository (recordings stay local).

| Experiment | Result |
|---|---|
| A. MediaPipe Hands vs Pose | both wrists found in 0.9–15 % vs 100 % of frames |
| B. Audio–video sync (claps) | video 45 ± 8 ms behind audio → 60 ms correction |
| C. Phrase detection, fast live round | 43 of ~45 phrases (VAD-based version: 39) |
| D. Word onsets vs hand labels | "six" +11 ± 59 ms with the /s/-vowel rule |
| E. Waves per phrase | median 1.9–2.4, no correct 67 rejected |
| F. Live panel reaction | 1.13 s → 0.60 s |
| G. Distractors | speech only, motion only, hands together, small motion: 0 × 67 |

## Repository

```
code/      the app: app.py (main loop), pose.py, motion.py (gesture DSP), kws_stream.py (speech),
           fusion.py, scoring.py, game.py, ui.py, audio_io.py, config.py (all parameters)
tools/     training, recording, experiments, video rendering
models/    kws.joblib (speech model in use), kws_sc_only.joblib (Speech Commands only, for comparison)
results/   experiment figures and metrics
report/    final report (IEEE template, compile main.tex with XeLaTeX) and proposal
67Meter_簡報_v2.pptx   presentation slides
```

`code/speech.py`, `vad.py`, `dtw.py` and `kws.py` are the first speech pipeline (VAD
segmentation + keyword spotting). The app now uses the streaming detector `kws_stream.py`
(`KWS_STREAM = True`); setting it to `False` switches back to the first pipeline.

## Acknowledgements

MediaPipe (Google), the Speech Commands dataset (P. Warden), scikit-learn.
