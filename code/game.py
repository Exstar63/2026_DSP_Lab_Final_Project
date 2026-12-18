"""Game flow around the detector: menu -> countdown -> timed round -> results + name
-> leaderboard. Only the PLAYING (and the short ENDING grace) state scores 67s.

States
  MENU       choose the round length (1/2/3), Space/Enter starts, leaderboard shown
  COUNTDOWN  3-2-1-GO
  PLAYING    timer runs; speech + motion are fused and scored
  ENDING     "TIME'S UP": GAME_GRACE_S more to finish phrases that started in time
  RESULT     final score + stats; type a name, Enter saves, Esc skips -> MENU"""
import json
import os
import time

import numpy as np
import cv2

import config as C
from ui import text, shade, FONT, YELLOW, WHITE, GREY, GREEN, RED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MENU, COUNTDOWN, PLAYING, ENDING, RESULT = "menu", "countdown", "playing", "ending", "result"


class Game:
    def __init__(self, lb_path=os.path.join(ROOT, C.LEADERBOARD)):
        self.state = MENU
        self.idx = C.GAME_DEFAULT_IDX
        self.t_state = 0.0
        self.t_start = self.t_end = 0.0
        self.lb_path = lb_path
        self.board = self._load()
        self.stats = None
        self.name = ""
        self.saved_rank = None

    # ---------------- properties used by the app ----------------
    @property
    def duration(self):
        return C.GAME_DURATIONS_S[self.idx]

    @staticmethod
    def label(duration):
        """'67/4 s' etc. for a round length (falls back to seconds)."""
        for d, lab in zip(C.GAME_DURATIONS_S, C.GAME_LABELS):
            if abs(d - duration) < 1e-6:
                return lab
        return f"{duration:g} s"

    @property
    def scoring(self):
        """Fusion runs (and may score) only in these states."""
        return self.state in (PLAYING, ENDING)

    def accept_speech(self, ev):
        """During the grace period only phrases that started before time's up count."""
        if self.state == PLAYING:
            return True
        return self.state == ENDING and ev.t0 <= self.t_end

    @property
    def motion_only_allowed(self):
        return self.state == PLAYING

    # ---------------- state machine ----------------
    def start(self, now):
        self.state, self.t_state = COUNTDOWN, now

    def update(self, now, scorer, fusion):
        """Advance the timers. Returns "round_start" when the scoring must be reset."""
        if self.state == COUNTDOWN and now - self.t_state >= C.GAME_COUNTDOWN_S:
            self.state, self.t_state = PLAYING, now
            self.t_start, self.t_end = now, now + self.duration
            return "round_start"
        if self.state == PLAYING and now >= self.t_end:
            self.state, self.t_state = ENDING, now
        elif self.state == ENDING and now - self.t_state >= C.GAME_GRACE_S:
            self.state, self.t_state = RESULT, now
            self.stats = self._stats(scorer)
            self.name, self.saved_rank = "", None
        return None

    def key(self, k, now):
        """Handle a key. Returns (consumed, action) with action in {None, "quit"}."""
        if self.state == MENU:
            if k in (ord("1"), ord("2"), ord("3")) and k - ord("1") < len(C.GAME_DURATIONS_S):
                self.idx = k - ord("1")
                return True, None
            if k in (ord(" "), 13):
                self.start(now)
                return True, None
            if k in (ord("q"), 27):
                return True, "quit"
            return False, None
        if self.state in (COUNTDOWN, PLAYING, ENDING):
            if k == 27:                                   # Esc: abort the round
                self.state = MENU
                return True, None
            return False, None
        if self.state == RESULT:                           # name entry
            if self.saved_rank is not None:                # already saved: any key -> menu
                if k in (13, 27, ord(" ")):
                    self.state = MENU
                return True, None
            if k == 13:                                    # Enter: save
                self._save(self.name.strip() or "player")
                return True, None
            if k == 27:                                    # Esc: skip
                self.state = MENU
                return True, None
            if k == 8 and self.name:                       # Backspace
                self.name = self.name[:-1]
                return True, None
            if 32 <= k < 127 and len(self.name) < 12:      # printable ASCII (OpenCV text)
                self.name += chr(k)
                return True, None
            return True, None
        return False, None

    # ---------------- results + leaderboard ----------------
    def _stats(self, scorer):
        h = scorer.history
        waves = [r.waves for r in h if np.isfinite(r.waves)]
        return dict(score=int(scorer.total_points), n67=len(h), best_combo=int(scorer.best_combo),
                    avg_waves=float(np.mean(waves)) if waves else 0.0,
                    best_67=float(max((r.total for r in h), default=0.0)),
                    duration=self.duration, date=time.strftime("%m/%d %H:%M"))

    def _load(self):
        try:
            with open(self.lb_path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return []

    def _save(self, name):
        rec = dict(self.stats, name=name)
        self.board.append(rec)
        os.makedirs(os.path.dirname(self.lb_path), exist_ok=True)
        with open(self.lb_path, "w", encoding="utf-8") as f:
            json.dump(self.board, f, indent=1)
        same = self.top(rec["duration"], 1000)
        self.saved_rank = 1 + same.index(rec)

    def top(self, duration, n=5):
        b = [r for r in self.board if abs(r.get("duration", -1) - duration) < 1e-6]
        return sorted(b, key=lambda r: -r["score"])[:n]

    def rank_if_saved(self):
        """Rank the current result would get (1 = best) for its duration."""
        b = self.top(self.stats["duration"], 1000)
        return 1 + sum(r["score"] > self.stats["score"] for r in b)

    # ---------------- drawing ----------------
    def draw(self, img, now, px):
        """Overlays for the current state. px = x of the right panel (camera area width)."""
        if self.state == MENU:
            self._menu(img)
        elif self.state == COUNTDOWN:
            left = C.GAME_COUNTDOWN_S - (now - self.t_state)
            s = str(int(np.ceil(left))) if left > 0.25 else "GO!"
            (tw, th), _ = cv2.getTextSize(s, FONT, 6.0, 12)
            text(img, s, (px // 2 - tw // 2, img.shape[0] // 2 + th // 2 - 60), 6.0, YELLOW, 12)
        elif self.state in (PLAYING, ENDING):
            self._timer(img, now)
            if self.state == ENDING:
                s = "TIME'S UP!"
                (tw, _), _ = cv2.getTextSize(s, FONT, 2.5, 6)
                text(img, s, (px // 2 - tw // 2, img.shape[0] // 2 - 40), 2.5, RED, 6)
        elif self.state == RESULT:
            self._result(img, px)

    def _timer(self, img, now):
        left = max(0.0, self.t_end - now)
        col = RED if left <= 5 else WHITE
        sec = int(np.ceil(left))
        text(img, f"{sec // 60}:{sec % 60:02d}", (20, 105), 1.6, col, 3)
        x0, y0, w = 20, 118, 240
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + 12), GREY, 1)
        cv2.rectangle(img, (x0 + 1, y0 + 1), (x0 + 1 + int((w - 2) * left / self.duration), y0 + 11), col, -1)

    def _menu(self, img):
        x0, y0 = 20, 75
        shade(img, x0 - 10, y0 - 10, x0 + 400, y0 + 400, 0.6)
        text(img, "choose round length:", (x0, y0 + 25), 0.7, WHITE)
        x = x0 + 5
        for i, lab in enumerate(C.GAME_LABELS):            # laid out by measured width
            sel = i == self.idx
            sc, th = (0.65, 2) if sel else (0.55, 1)
            s = f"[{i + 1}] {lab}"
            text(img, s, (x, y0 + 65), sc, YELLOW if sel else GREY, th)
            x += cv2.getTextSize(s, FONT, sc, th)[0][0] + 18
        text(img, "SPACE  to start", (x0, y0 + 115), 1.0, GREEN, 2)
        text(img, 'wave + shout "six seven"!', (x0, y0 + 150), 0.6, WHITE)
        text(img, f"TOP 5  ({self.label(self.duration)})", (x0, y0 + 200), 0.7, YELLOW)
        rows = self.top(self.duration)
        if not rows:
            text(img, "no scores yet", (x0 + 10, y0 + 232), 0.55, GREY)
        for i, r in enumerate(rows):
            text(img, f"{i + 1}. {r['name'][:12]:12s} {r['score']:5d}  ({r['n67']} x 67)",
                 (x0 + 10, y0 + 232 + 28 * i), 0.55, WHITE)
        text(img, "q quit", (x0, y0 + 385), 0.45, GREY)

    def _result(self, img, px):
        H = img.shape[0]
        shade(img, 0, 0, px, H, 0.7)
        st = self.stats
        cx = px // 2
        def ctext(s, y, sc, col, th=1):
            (tw, _), _ = cv2.getTextSize(s, FONT, sc, th)
            text(img, s, (cx - tw // 2, y), sc, col, th)
        ctext("TIME'S UP!", 90, 1.4, YELLOW, 3)
        ctext(f"{st['score']}", 190, 3.0, WHITE, 5)
        ctext(f"{st['n67']} x 67   best combo x{st['best_combo']}   {self.label(st['duration'])}", 240, 0.75, WHITE)
        ctext(f"avg {st['avg_waves']:.1f} waves per 67   best 67: {st['best_67']:.0f} pts", 275, 0.65, GREY)
        if self.saved_rank is None:
            ctext(f"rank #{self.rank_if_saved()} on the {self.label(st['duration'])} board", 325, 0.7, GREEN)
            ctext("type your name, Enter = save, Esc = skip", 365, 0.6, GREY)
            blink = "_" if int(time.time() * 2) % 2 == 0 else " "
            ctext(f"> {self.name}{blink}", 410, 1.0, YELLOW, 2)
        else:
            ctext(f"saved as #{self.saved_rank}!  Enter = menu", 335, 0.75, GREEN)
            for i, r in enumerate(self.top(st["duration"])):
                col = YELLOW if (i + 1) == self.saved_rank else WHITE
                ctext(f"{i + 1}. {r['name'][:12]:12s} {r['score']:5d}", 380 + 30 * i, 0.65, col)
