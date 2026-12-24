"""All tunable parameters in one place (starting values from build_plan.md section 4)."""

# ---- camera ----
CAM_PREFER = ("w300",)   # cameras matched by name part, in this order (external webcam)
CAM_INDEX = 0            # fallback index when no preferred camera is found
CAM_WIDTH = 1280         # requested capture size (the camera may give something else)
CAM_HEIGHT = 720
CAM_FPS = 30             # requested frame rate (real rate varies, always use timestamps)
# capture-to-read delay of the webcam: a frame is exposed ~2 frame periods before
# cap.read() returns it. Measured on 6 claps (12/18, tools/check_sync.py): motion
# peak 45 +/- 8 ms after the audio click (peak = just before contact, so a slight
# under-estimate); the frames show the hands meeting 60-80 ms after the click.
# -> 60 ms, subtracted from every frame timestamp (residual error < half a frame).
VIDEO_LATENCY_S = 0.060

# ---- body tracking (MediaPipe Pose) = main tracker ----
TRACKER = "pose"         # "pose" (main) or "hands" (comparison only)
POSE_MODEL_COMPLEXITY = 1  # 0 lite, 1 full (bundled); 2 heavy is not bundled in 0.10.21
POSE_SMOOTH = True       # MediaPipe's own temporal landmark filter (check its lag for sync)
POSE_MIN_DET_CONF = 0.5
POSE_MIN_TRACK_CONF = 0.5
POSE_WRISTS = (15, 16)   # left / right wrist landmark ids
POSE_SHOULDERS = (11, 12)  # shoulder ids -> shoulder width = amplitude scale
VIS_MIN = 0.0            # min landmark visibility to accept a wrist (0 = accept all)

# ---- hand tracking (MediaPipe Hands) = comparison only ----
MP_MODEL_COMPLEXITY = 1  # 0 = lite (faster), 1 = full (more accurate)
MP_MIN_DET_CONF = 0.5    # detection confidence threshold
MP_MIN_TRACK_CONF = 0.5  # tracking confidence threshold
PALM_IDS = (0, 5, 9, 13, 17)  # wrist + four finger bases: their mean = palm centre

# ---- audio ----
AUDIO_FS = 16000         # sampling rate (Hz)
AUDIO_BLOCK = 320        # samples per callback block (20 ms)
# preferred input devices, matched by name part in this order (the Windows default
# input on the laptop is an empty USB audio interface -> silence). The first match
# is the MME entry, which accepts 16 kHz (WASAPI shared mode would need 48 kHz).
# w300 = demo webcam mic (note: steady tones at 2.4-4.8 kHz in the 12/18 test);
# laptop array = backup.
MIC_PREFER = ("w300", "Microphone Array")

# ---- motion analysis ----
MOTION_FS = 30.0         # uniform resampling rate of the hand signals (Hz)
MOTION_WIN_S = 2.0       # analysis window length (s)
MOTION_HOP_S = 0.25      # analysis hop (s)
BP_LOW_HZ = 1.0          # band-pass lower cutoff (Hz)
BP_HIGH_HZ = 5.0         # band-pass upper cutoff (Hz)
BP_ORDER = 2             # Butterworth order (per band edge)
NFFT_MOTION = 512        # zero-padded FFT length -> 30/512 = 0.06 Hz bins
CORR_PASS = -0.6         # corr(yL, yR) must be below this for a 67
F0_RANGE_HZ = (1.2, 5.0) # valid waving frequency range (natural pace 1.6-2.1 Hz in our takes)
AMP_MIN = 0.15           # min RMS of filtered motion, in shoulder widths (tune)
MOTION_HISTORY_S = 10.0  # live buffer length (s)
# live readout on the right panel: shorter window, recomputed every frame, so the bars
# follow the hands within ~0.3-0.6 s (the 2 s detection window lags ~1.1-1.3 s).
# Speed = instantaneous frequency (waves in the last LIVE_FREQ_S), not the FFT peak,
# which reads ~0.1-0.2 Hz low in a short window. Detection / scoring are unchanged.
MIN_FPS = 6.0            # analysis needs at least this frame rate in a window (waving at
                         # 1-3 Hz is still sampled above Nyquist; slower laptops run 10-20 fps)
LIVE_WIN_S = 1.0
LIVE_FREQ_S = 1.0
LIVE_FREQ_LAG_S = 0.25   # speed is measured on [t - 1.25, t - 0.25]: the phase estimate is
                         # biased at the newest edge (no future samples), ~10 % low there
LIVE_HOLD_S = 0.10       # a new status (OK / reason) must hold this long before it is shown

# ---- fusion (speech + motion) ----
FUSION_PAD_S = 0.5       # motion window = utterance +/- this (s), at least MOTION_WIN_S long
MOTION_ONLY_HOLD_S = 1.0 # motion-only mode: gesture must pass this long before a 67 counts
MOTION_ONLY_PERIOD_S = 2.0  # motion-only mode: at most one 67 per this many seconds
HINT_AFTER_S = 3.0       # gesture ok this long without a speech hit -> "say six seven!"
NONHIT_NEAR_S = 1.5      # a non-phrase event (lone "six" / "seven") within this time of a
                         # recognised phrase is a classifier drop-out inside a chant, not
                         # wrong words -> not shown (it waits this long to know)

# ---- scoring (each part 0..100; total = weighted mean of the parts available) ----
SCORE_WEIGHTS = dict(antiphase=0.20, waves=0.25, amplitude=0.15, rhythm=0.10,
                     pronunciation=0.15, energy=0.10, sync=0.05)
# (12/20 calibration on distractor takes: sync hardly separated good from off-beat speech
#  (43-49 vs 39) -> word-onset error +-60 ms vs a quarter period of ~100 ms; weight 0.15 -> 0.05)
CORR_PERFECT = -0.95     # corr at which the anti-phase score reaches 100
# waves per "six seven": hand periods counted from the instantaneous phase of yL - yR
# over one speech cycle ("six" -> next "six"; our natural pace: 1.6-1.8 periods)
WAVES_PASS = 1.5         # fewer waves than this per "six seven" -> no 67
WAVES_POINTS = ((1.5, 40.0), (2.0, 70.0), (3.0, 100.0))  # (waves, score) breakpoints
CYCLE_MAX_S = 2.0        # previous "six" further back than this -> no chain, use default
CYCLE_MIN_S = 0.6        # a "six" this soon after the previous one cannot be a new phrase
                         # (natural cycle 0.88-0.96 s) -> duplicate / mis-timed event, skipped
CYCLE_DEFAULT_S = 1.0    # counting window for the first "six seven" of a chain (s)
AMP_RANGE = (0.15, 0.7)  # RMS amplitude (shoulder widths) -> 0..100
PERIOD_CV_RANGE = (0.03, 0.20)  # stroke-period variation (std/mean) -> 100..0 (our takes: 0.03-0.09)
# (spectral peak/mean saturates at ~7.5 for a pure sine in a 2-3 s window, so it is not used)
SPEECH_DIST_RANGE = (0.05, 0.40)  # (perfect, threshold) distance -> 100..0 pronunciation points;
                                  # overwritten by speech.make_recognizer() for the method in use
LEVEL_RANGE_DB = (-42.0, -26.0)   # utterance level -> 0..100 (w300: normal speech -36..-34 dB,
                                  # loudest phrases -31 dB; old -40..-10 gave everyone 9-29)
COMBO_GAP_S = 4.0        # next 67 within this time keeps the combo
COMBO_STEP = 0.25        # multiplier = 1 + COMBO_STEP * (combo - 1), capped
COMBO_MAX_MULT = 3.0

# ---- speech: features (MFCC, ported from Lab 9) ----
FRAME_LEN_S = 0.025      # 25 ms frame (400 samples at 16 kHz)
FRAME_HOP_S = 0.010      # 10 ms hop (160 samples)
NFFT_SPEECH = 512        # FFT length per frame
PRE_EMPH = 0.95          # pre-emphasis coefficient (same as Lab 9)
N_MEL = 26               # Mel filter banks
N_MFCC = 13              # cepstral coefficients kept (c0 included, CMVN removes level)
MEL_FMIN = 60.0          # Hz, skip DC / mains hum
MEL_FMAX = 8000.0        # Hz (= fs/2)
USE_CMVN = True          # cepstral mean/variance normalisation per utterance

# ---- speech: voice activity detection ----
VAD_NOISE_S = 1.0        # first 1 s of a stream = noise floor estimate
VAD_ON_DB = 10.0         # frame is speech if energy > noise floor + this
VAD_ZCR_DB = 6.0         # ...or a high-ZCR (fricative /s/) frame above floor + this
                         # (6 dB: hissy room noise itself sways a few dB around the floor)
VAD_ZCR_MIN = 0.25       # zero crossings per sample that count as a fricative
VAD_HANGOVER_S = 0.20    # speech ends after this much silence
VAD_PAD_S = 0.05         # extra audio kept before / after a segment
SEG_MIN_S = 0.30         # shorter segments are dropped (clicks, coughs)
SEG_MAX_S = 1.50         # longer speech is split at the quietest frame
VAD_FLOOR_ALPHA = 0.995  # slow update of the noise floor during silence (live)
VAD_FLOOR_MIN_DB = -75.0 # floor never below this (digital silence / phone noise gates)

# ---- speech: DTW template matching ----
DTW_BAND = 0.25          # Sakoe-Chiba band, fraction of the longer sequence
DTW_THRESHOLD = 3.5      # hit if (path-normalised) distance < this -> tune with tools/speech_eval.py
DTW_REJECT_NEG = True    # also require: nearest template is a "six seven", not a negative word
POS_LABEL = "six_seven"  # template label of the target phrase
NEG_LABELS = ("sixty", "seventy", "seven_six", "six", "seven", "talk")
SPEECH_POLL_S = 0.05     # worker checks for finished segments every 50 ms

# ---- speech: which recogniser ----
# "kws" = word classifier trained on Speech Commands v0.02 (tools/train_kws.py),
# "dtw" = template matching. kws falls back to dtw if models/kws.joblib is missing.
SPEECH_METHOD = "kws"

# ---- speech: keyword spotting (KWS) classifier ----
KWS_MODEL = "models/kws.joblib"   # relative to the project root
KWS_CLASSES = ("six", "seven", "other", "noise")
KWS_WIN_S = 0.8          # classifier input = 0.8 s around the word (shorter than the 1 s
                         # clips, so less of the neighbouring word gets in the window)
KWS_HOP_S = 0.10         # sliding-window hop over a speech segment
KWS_CONTEXT_S = 0.40     # audio kept around a VAD segment for the sliding windows
KWS_WORD_TH = 0.60       # posterior a word needs in at least one window
KWS_GAP_S = (0.15, 1.20) # "seven" must peak this long after "six" (window centres)
# training (tools/train_kws.py)
KWS_OTHER_PER_WORD = 200 # clips per non-target word for the "other" class (33 words)
KWS_SNR_DB = (0.0, 20.0) # random SNR range of the added noise during training
KWS_NOISY_PROB = 0.85    # fraction of training copies that get noise
KWS_COPIES = 2           # augmented copies per training clip
KWS_SHIFT_S = 0.12       # random time shift +- (s)
KWS_GAIN_DB = 10.0       # random gain +- (dB)
KWS_CONTEXT_PROB = 0.5   # fraction of copies with another word right before / after
                         # (live, "six" and "seven" follow each other within ~0.1 s)

# ---- game (start screen, timed rounds, leaderboard) ----
GAME_DURATIONS_S = (67 / 4, 67 / 2, 67.0)  # round lengths (16.75 / 33.5 / 67 s), keys 1 / 2 / 3
GAME_LABELS = ("67/4 s", "67/2 s", "67 s")  # how they are shown
GAME_DEFAULT_IDX = 1     # 67/2 s
GAME_COUNTDOWN_S = 3.0   # 3-2-1 before the round
GAME_GRACE_S = 1.5       # after time's up: still accept phrases that started before the end
LEADERBOARD = "data/leaderboard.json"   # relative to the project root

# ---- speech: phrases and word onsets (12/20) ----
KWS_PEAK_SEP_S = 0.30    # two "six" (or "seven") peaks closer than this = the same word
KWS_S_MAX_S = 0.12       # word onset = start of the /s/ hiss, at most this long before the vowel
KWS_VOWEL_ZCR = 0.15     # a frame with fewer zero crossings per sample (and loud) = vowel
PHRASE_DEDUP_S = 0.30    # same "six" reported by two neighbouring segments -> keep one
KWS_PERFECT_P = 0.95     # min(p_six, p_seven) at or above this = 100 pronunciation points
DTW_PERFECT_FRAC = 0.6   # DTW fallback: distance <= 0.6 x threshold = 100 points

# ---- speech: streaming KWS without the VAD gate (code/kws_stream.py, 12/20) ----
KWS_STREAM = True        # True: phrases from the classifier output (robust in noise);
                         # False: VAD segments -> recognize_all (speech.SpeechWorker)
KWS_STREAM_HOP_S = 0.05  # streaming window step. 0.1 s was too coarse for a fast chant
                         # (~0.8 s per phrase, hands ~3 Hz): the "six" plateau shrank to one
                         # window and was dropped. 0.05 s: fast live round 35 -> 42 phrases,
                         # all 11 templates, no new false hits on wrong words / claps (12/20)
KWS_RUN_ON = 0.5         # a word = run of windows with p >= this ...
KWS_RUN_MIN_N = {"six": 2, "seven": 1}  # ... at least this many windows long (0.05 s steps) ...
                         # "seven": 1 since 12/21: other players chant so fast (~1.2 phrases/s)
                         # that "seven" wins only one 0.8 s window; a lone 1-window "seven" is
                         # used for pairing only, never shown as "seven without six"
                         # ... whose peak is >= KWS_WORD_TH
KWS_EDGE_OFFSET = {"six": 0.03, "seven": -0.12}  # rising edge -> word onset (s), measured
                         # on our chant takes against the /s/ hiss onsets (0.05 s steps)
KWS_SIX_ISOLATED_OFFSET = 0.19  # a "six" after silence (no "seven" ended in the last
                         # KWS_CHAIN_S): p(six) already rises when the word enters the 0.8 s
                         # window -> edge ~0.19 s early (11 hand-labelled templates); in a chant
                         # the previous "seven" fills the window and the chant offset applies
KWS_CHAIN_S = 0.4
KWS_MIN_SNR_DB = 6.0     # speech events must be this much louder than the room-noise floor
KWS_HIT_MIN_SNR_DB = 6.0 # a "six seven" phrase must also be this much above the room floor (12/21:
                         # in the crowded demo hall the classifier found phrases in the chatter while
                         # the player only moved; those sat 2-5 dB over the floor, our own >= 8 dB).
                         # Lower it for a quiet player, raise it in a louder room.
KWS_PAIR_GAP_S = (0.05, 0.65)  # "seven" onset this long after "six" onset -> one phrase.
                         # Max: a lone "six" gave a false "seven" 0.71-0.78 s later (its "-ks"
                         # tail at the window edge); 0.80 -> 0.65 removed those (lone six 2/3
                         # -> 0/3). Min: in a fast live chant the corrected "seven" onset came
                         # only 0.07-0.15 s after "six" -> split into two non-hits; 0.15 -> 0.05
                         # gave live1 32 -> 36 phrases, no new false hits (12/20)
KWS_UNPAIRED_S = 1.2     # a "six" with no "seven" after this long -> non-hit event
KWS_OTHER_MIN_S = 1e9    # "other" runs are NOT turned into events: on the w300 the silent
                         # room (steady electrical tones) is classed "other", not "noise"
                         # (not in the training noise) -> false "wrong words". Wrong words
                         # still show up as "six without seven" / "seven without six".
