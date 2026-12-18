"""MediaPipe Hands wrapper (comparison tracker; Pose is the main one, see pose.py):
one BGR frame -> left/right palm-centre heights and palm size.

Conventions
- The frame is mirrored BEFORE tracking (selfie view), so the hand on the left of
  the screen is the user's left hand. We assign left/right by x position instead of
  MediaPipe's handedness label, which flips easily when the hands cross or blur.
- Heights are in units of frame height with "up" positive: y = 1 - lm.y.
- Palm size = distance wrist (lm 0) -> middle-finger base (lm 9), also in frame-height
  units, so amplitude / palm size is independent of the distance to the camera
  (TA feedback: Hands has no shoulder landmarks).
"""
import numpy as np
import cv2
import mediapipe as mp

import config as C
from tracks import TrackObs

_mp_hands = mp.solutions.hands
_mp_draw = mp.solutions.drawing_utils


class HandTracker:
    def __init__(self):
        # video mode (static_image_mode=False) -> tracking between frames, much faster
        self.hands = _mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=C.MP_MODEL_COMPLEXITY,
            min_detection_confidence=C.MP_MIN_DET_CONF,
            min_tracking_confidence=C.MP_MIN_TRACK_CONF,
        )

    def process(self, frame_bgr_mirrored: np.ndarray, t: float) -> TrackObs:
        """Track hands in an already mirrored BGR frame captured at time t."""
        h, w = frame_bgr_mirrored.shape[:2]
        rgb = cv2.cvtColor(frame_bgr_mirrored, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB
        rgb.flags.writeable = False                                # lets MediaPipe avoid a copy
        res = self.hands.process(rgb)
        obs = TrackObs(t=t)
        if not res.multi_hand_landmarks:
            return obs

        found = []  # (x_centre, y_up, palm_size, landmarks)
        for lms in res.multi_hand_landmarks:
            pts = np.array([[p.x, p.y] for p in lms.landmark])   # 21 x 2, normalised
            c = pts[list(C.PALM_IDS)].mean(axis=0)                 # palm centre
            # palm size in frame-height units: scale x by aspect ratio w/h first
            d = (pts[9] - pts[0]) * np.array([w / h, 1.0])
            found.append((c[0], 1.0 - c[1], float(np.hypot(*d)), lms))
        obs.raw = [f[3] for f in found]
        palms = []

        found.sort(key=lambda f: f[0])          # sort by x: leftmost first
        if len(found) == 1:
            # one hand only: decide side by which half of the screen it is in
            side = "L" if found[0][0] < 0.5 else "R"
            pairs = [(side, found[0])]
        else:
            pairs = [("L", found[0]), ("R", found[-1])]
        for side, (x, y, palm, _) in pairs:
            setattr(obs, "x" + side, float(x))
            setattr(obs, "y" + side, float(y))
            setattr(obs, "vis" + side, 1.0)       # Hands gives no per-hand visibility
            palms.append(palm)
        obs.scale = float(np.mean(palms))           # palm size = amplitude scale
        return obs

    @staticmethod
    def draw(frame, obs: TrackObs):
        """Draw the landmark skeletons onto frame (in place)."""
        for lms in (obs.raw or []):
            _mp_draw.draw_landmarks(frame, lms, _mp_hands.HAND_CONNECTIONS)

    def close(self):
        self.hands.close()
