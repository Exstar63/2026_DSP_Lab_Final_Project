"""On-screen display, drawn with OpenCV onto the mirrored camera frame (1280 x 720).

Layout: right panel = score, combo, live gesture readouts (corr, speed, amplitude);
bottom strip = band-passed wrist heights of the last few seconds with speech /
67 markers; centre = "67!" banner with the sub-scores, or a miss / hint message."""
import numpy as np
import cv2

import config as C

FONT = cv2.FONT_HERSHEY_DUPLEX
COL_L = (255, 140, 30)      # left wrist (BGR, blue-ish)
COL_R = (30, 140, 255)      # right wrist (orange)
GREEN, RED, WHITE, GREY, YELLOW = (60, 220, 60), (60, 60, 240), (255, 255, 255), (160, 160, 160), (0, 230, 255)
PART_NAMES = dict(antiphase="anti-phase", waves="waves / 67", amplitude="amplitude", rhythm="rhythm",
                  pronunciation="pronunciation", energy="energy", sync="voice-hand sync")


def text(img, s, org, scale=0.7, col=WHITE, th=1):
    """Text with a dark outline so it is readable on any background."""
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, col, th, cv2.LINE_AA)


def shade(img, x0, y0, x1, y1, alpha=0.55):
    """Darken a rectangle (semi-transparent panel)."""
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (roi * (1 - alpha)).astype(np.uint8)


def bar(img, x, y, w, h, frac, col, mark=None):
    """Horizontal bar 0..1 with an optional threshold mark (0..1)."""
    cv2.rectangle(img, (x, y), (x + w, y + h), GREY, 1)
    f = float(np.clip(frac, 0, 1)) if np.isfinite(frac) else 0.0
    cv2.rectangle(img, (x + 1, y + 1), (x + 1 + int((w - 2) * f), y + h - 1), col, -1)
    if mark is not None:
        xm = x + int(w * mark)
        cv2.line(img, (xm, y - 3), (xm, y + h + 3), WHITE, 2)


class UI:
    PANEL_W = 360
    STRIP_H = 190                    # bottom strip = wave plot + footer
    FOOTER_H = 30                    # status line under the plot
    PLOT_S = 5.0                     # seconds shown in the bottom plot

    def __init__(self):
        self.banner = None           # (t_shown, Outcome) of the last 67
        self.message = None          # (t_shown, text, colour)
        self.marks = []              # (t, kind) markers for the plot: "six", "seven", "hit", "miss"

    def reset(self):
        """New round: clear banner, message and plot markers."""
        self.banner = None
        self.message = None
        self.marks = []

    # ---- events from the app ----
    def on_outcome(self, o):
        if o.kind == "hit":
            self.banner = (o.t, o)
            self.marks.append((o.result.t, "hit"))
        else:
            self.message = (o.t, o.text, RED if o.kind == "miss" else YELLOW)
            if o.speech is not None:
                self.marks.append((0.5 * (o.speech.t0 + o.speech.t1), "miss"))

    def on_speech(self, ev):
        """6 / 7 markers only for recognised phrases: an unpaired word ("seven without
        six") drawn as a lone 7 looked like a wrong order on the plot."""
        if not ev.hit:
            return
        for tt, k in ((ev.t_six, "six"), (ev.t_seven, "seven")):
            if np.isfinite(tt):
                self.marks.append((tt, k))

    # ---- drawing ----
    def draw(self, img, t_now, mf, buf, scorer, status):
        H, W = img.shape[:2]
        px = W - self.PANEL_W
        shade(img, px, 0, W, H)
        shade(img, 0, H - self.STRIP_H, px, H)
        text(img, "67 METER", (20, 45), 1.3, YELLOW, 2)
        self._panel(img, px, mf, scorer)
        self._plot(img, 0, H - self.STRIP_H, px, self.STRIP_H - self.FOOTER_H, t_now, buf)
        self._footer(img, 0, H - self.FOOTER_H, px, mf, status)
        self._banner(img, t_now, px)

    def _panel(self, img, x, mf, scorer):
        x0 = x + 20
        text(img, "SCORE", (x0, 45), 0.7, GREY)
        text(img, f"{scorer.total_points}", (x0, 115), 2.2, WHITE, 3)
        cmb_col = YELLOW if scorer.combo >= 2 else GREY
        text(img, f"COMBO x{scorer.combo}", (x0, 160), 1.0, cmb_col, 2)
        text(img, f"67s: {scorer.count}   best combo: {scorer.best_combo}", (x0, 192), 0.55, GREY)

        # gesture state
        y = 245
        if mf.ok:
            text(img, "GESTURE OK", (x0, y), 0.9, GREEN, 2)
        else:
            text(img, mf.reason.upper() if mf.reason else "...", (x0, y), 0.8, RED, 2)

        # anti-phase: corr from +1 (bad) to -1 (good), bar shows (1 - corr) / 2
        y = 290
        text(img, f"anti-phase   corr {mf.corr:+.2f}", (x0, y), 0.55)
        bar(img, x0, y + 10, 300, 16, (1 - mf.corr) / 2, GREEN if mf.corr < C.CORR_PASS else RED,
            mark=(1 - C.CORR_PASS) / 2)
        y = 355
        bpm = 60 * mf.f0 if np.isfinite(mf.f0) else 0
        text(img, f"speed   {bpm:3.0f} BPM ({mf.f0:.2f} Hz)" if np.isfinite(mf.f0) else "speed   -", (x0, y), 0.55)
        lo, hi = C.F0_RANGE_HZ
        bar(img, x0, y + 10, 300, 16, (mf.f0 if np.isfinite(mf.f0) else 0) / 4.0,
            GREEN if (np.isfinite(mf.f0) and lo <= mf.f0 <= hi) else RED, mark=lo / 4.0)
        y = 420
        text(img, f"amplitude   {mf.amp:.2f} shoulder widths", (x0, y), 0.55)
        bar(img, x0, y + 10, 300, 16, mf.amp / 1.0, GREEN if mf.amp >= C.AMP_MIN else RED,
            mark=C.AMP_MIN / 1.0)

        # breakdown of the last 67 (stays until the next one)
        y = 485
        if scorer.history:
            r = scorer.history[-1]
            wv = f",  {r.waves:.1f} waves" if np.isfinite(r.waves) else ""
            text(img, f"last 67: {r.total:.0f} pts{wv}", (x0, y), 0.6, YELLOW)
            y += 32
            for k, v in r.parts.items():
                if np.isfinite(v):
                    text(img, PART_NAMES[k], (x0 + 5, y), 0.5, WHITE)
                    bar(img, x0 + 165, y - 12, 135, 13, v / 100, GREEN if v >= 60 else (0, 160, 230))
                    y += 27

    def _plot(self, img, x, y, w, h, t_now, buf):
        tu, a, b = buf.filtered_tail(self.PLOT_S)
        text(img, "wrist heights (band-passed)", (x + 15, y + 22), 0.5, GREY)
        if len(tu) < 2:
            return
        t1 = tu[-1]
        sx = lambda tt: int(x + 10 + (w - 20) * (tt - (t1 - self.PLOT_S)) / self.PLOT_S)
        mid, amp = y + h // 2 + 10, (h - 50) / 2
        sy = lambda v: int(mid - np.clip(v, -1.2, 1.2) / 1.2 * amp)
        cv2.line(img, (x + 10, mid), (x + w - 10, mid), (90, 90, 90), 1)
        # markers: speech onsets, hits, misses
        self.marks = [(tt, k) for tt, k in self.marks if tt > t1 - self.PLOT_S - 1]
        for tt, k in self.marks:
            if tt < t1 - self.PLOT_S:
                continue
            col = {"six": YELLOW, "seven": YELLOW, "hit": GREEN, "miss": RED}[k]
            xx = sx(tt)
            cv2.line(img, (xx, y + 30), (xx, y + h - 5), col, 1 if k in ("six", "seven") else 2)
            if k in ("six", "seven"):
                text(img, "6" if k == "six" else "7", (xx + 3, y + 45), 0.5, col)
        for sig, col in ((a, COL_L), (b, COL_R)):
            pts = np.stack([[sx(tt) for tt in tu], [sy(v) for v in sig]], axis=1).astype(np.int32)
            cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        text(img, "left", (x + w - 120, y + 22), 0.5, COL_L)
        text(img, "right", (x + w - 65, y + 22), 0.5, COL_R)

    def _footer(self, img, x, y, w, mf, status):
        """One status line under the plot: mode, fps, wrists, mic meter, key hints."""
        yt = y + 21
        mode_col = GREEN if status.get("speech") else YELLOW
        text(img, status.get("mode", ""), (x + 15, yt), 0.5, mode_col)
        fps = status.get("fps", 0)
        text(img, f"{fps:4.1f} fps", (x + 200, yt), 0.5,
             GREEN if fps >= 25 else (YELLOW if fps >= 12 else RED))
        text(img, f"wrists {100 * mf.both_frac:3.0f} %", (x + 300, yt), 0.5, GREY)
        if "mic_db" in status:
            db = status["mic_db"]
            text(img, f"mic {db:4.0f} dB", (x + 425, yt), 0.5, GREY)
            bar(img, x + 545, y + 10, 90, 12, (db + 80) / 80, GREEN)
        if status.get("paused"):
            text(img, "PAUSED", (x + 425, yt), 0.5, YELLOW)
        if status.get("audio_drops"):
            text(img, f"audio drops {status['audio_drops']}", (x + 425, y - 8), 0.5, RED)
        if status.get("rec"):
            cv2.circle(img, (x + w - 20, y - 14), 7, RED, -1)
        keys = status.get("keys", "f full  m mode  d arms  s test")
        (tw, _), _ = cv2.getTextSize(keys, FONT, 0.45, 1)
        text(img, keys, (x + w - tw - 12, yt), 0.45, GREY)

    def _banner(self, img, t_now, px):
        H = img.shape[0]
        if self.banner is not None:
            t0, o = self.banner
            age = t_now - t0
            if age < 2.0:
                r = o.result
                cx = px // 2
                s = 2.6 + 1.0 * max(0.0, 0.25 - age) * 4        # pop-in
                (tw, th), _ = cv2.getTextSize("67!", FONT, s, 7)
                text(img, "67!", (cx - tw // 2, 70 + th), s, YELLOW, 7)
                wv = r.waves if np.isfinite(r.waves) else 0
                tag = "  BEST!" if wv >= 3 else ("  good" if wv >= 2 else "")
                sub = (f"{wv:.1f} waves{tag}   {r.total:.0f} pts"
                       + (f"  x{r.combo} -> +{r.points}" if r.combo > 1 else ""))
                (tw, _), _ = cv2.getTextSize(sub, FONT, 0.9, 2)
                text(img, sub, (cx - tw // 2, 70 + th + 40), 0.9, WHITE, 2)
                if age < 0.15:                                 # flash the border
                    cv2.rectangle(img, (0, 0), (px - 1, H - 1), YELLOW, 12)
        if self.message is not None:
            t0, msg, col = self.message
            if t_now - t0 < 1.5:
                (tw, _), _ = cv2.getTextSize(msg, FONT, 1.0, 2)
                text(img, msg, (px // 2 - tw // 2, H - self.STRIP_H - 25), 1.0, col, 2)
