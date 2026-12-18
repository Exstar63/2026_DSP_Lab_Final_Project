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
F0_RANGE_HZ = (1.5, 5.0) # valid waving frequency range
AMP_MIN = 0.15           # min RMS of filtered motion, in shoulder widths (tune)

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
