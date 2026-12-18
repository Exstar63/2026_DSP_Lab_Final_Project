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
