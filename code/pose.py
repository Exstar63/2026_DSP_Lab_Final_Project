"""MediaPipe Pose wrapper: one mirrored BGR frame -> wrist heights + shoulder width.

Why Pose instead of Hands: during the 67 the hands move ~1800 px/s, so each frame
smears a hand over about a palm length and the hand detector loses it (both hands
found in only 1-17 % of frames in our first takes). Pose estimates the wrists from
the whole arm (shoulder and upper arm hardly blur), which kept both wrists in 100 %
of frames and gave corr(yL, yR) = -0.95 on the same videos.

Conventions (same as hands.py): mirrored frame, left/right by screen x (not by the
landmark label), y = 1 - lm.y in frame heights (up positive), scale = shoulder width
in frame heights (lets amplitude be compared across distances to the camera)."""
import numpy as np
import cv2
import mediapipe as mp

import config as C
from tracks import TrackObs

_mp_pose = mp.solutions.pose
_mp_draw = mp.solutions.drawing_utils


class PoseTracker:
    def __init__(self, smooth=C.POSE_SMOOTH, complexity=C.POSE_MODEL_COMPLEXITY):
        self.pose = _mp_pose.Pose(
            static_image_mode=False,          # video mode: tracks between frames
            model_complexity=complexity,
            smooth_landmarks=smooth,
            enable_segmentation=False,
            min_detection_confidence=C.POSE_MIN_DET_CONF,
            min_tracking_confidence=C.POSE_MIN_TRACK_CONF,
        )

    def process(self, frame_bgr_mirrored: np.ndarray, t: float) -> TrackObs:
        h, w = frame_bgr_mirrored.shape[:2]
        rgb = cv2.cvtColor(frame_bgr_mirrored, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB
        rgb.flags.writeable = False
        res = self.pose.process(rgb)
        obs = TrackObs(t=t)
        if res.pose_landmarks is None:
            return obs
        lm = res.pose_landmarks.landmark
        obs.raw = res.pose_landmarks

        # wrists, ordered by screen x so "L" is always the hand on the left of the screen
        wr = sorted(((lm[i].x, 1.0 - lm[i].y, lm[i].visibility) for i in C.POSE_WRISTS),
                    key=lambda a: a[0])
        for side, (x, y, vis) in zip("LR", wr):
            if vis >= C.VIS_MIN:
                setattr(obs, "x" + side, float(x))
                setattr(obs, "y" + side, float(y))
            setattr(obs, "vis" + side, float(vis))

        # shoulder width in frame-height units (x scaled by the aspect ratio first)
        a, b = (lm[i] for i in C.POSE_SHOULDERS)
        obs.scale = float(np.hypot((a.x - b.x) * w / h, a.y - b.y))
        return obs

    ARM_LINKS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))  # shoulders, elbows, wrists

    @staticmethod
    def draw(frame, obs: TrackObs):
        """Arms (shoulder-elbow-wrist) + big dots on the two wrists (in place)."""
        if obs.raw is None:
            return
        h, w = frame.shape[:2]
        lm = obs.raw.landmark
        p = lambda i: (int(lm[i].x * w), int(lm[i].y * h))
        for a, b in PoseTracker.ARM_LINKS:
            cv2.line(frame, p(a), p(b), (240, 240, 240), 3, cv2.LINE_AA)
        for i in (11, 12, 13, 14):
            cv2.circle(frame, p(i), 6, (240, 240, 240), -1, cv2.LINE_AA)
        for side, col in (("L", (255, 128, 0)), ("R", (0, 128, 255))):
            x, y = getattr(obs, "x" + side), getattr(obs, "y" + side)
            if not np.isnan(x):
                cv2.circle(frame, (int(x * w), int((1 - y) * h)), 14, col, -1)

    def close(self):
        self.pose.close()


def make_tracker(name=C.TRACKER):
    """Factory: 'pose' (main) or 'hands' (comparison)."""
    if name == "pose":
        return PoseTracker()
    if name == "hands":
        from hands import HandTracker
        return HandTracker()
    raise ValueError(name)
