"""
ambient.py
Heal-O ambient awareness + proactive reminders (Phase 5a).

Runs the camera continuously at low FPS in a background thread. When a
face has been visible for STABLE_PRESENCE_FRAMES consecutive polls AND
a scheduled reminder is due, Heal-O politely chimes, pauses briefly,
and speaks the reminder.

Phase 5a scope: any face counts. Phase 5b will add face recognition so
the robot knows it's *you* specifically (not a stranger).

Coordination with the rest of the robot:
  - camera_busy_event   external components (e.g. live burn check) set
                        this to claim the camera. Ambient releases its
                        capture handle while the event is set.
  - speak_lock          a threading.Lock so ambient reminders never
                        talk over the wake-word response flow.

Demo mode (default): reminder intervals are short (~60-120s) so the
behavior is visible during a single demo session. Set the env var
HEAL_O_REMINDER_FACTOR to a number to scale up to realistic intervals.
"""

import os
import re
import threading
import time
from dataclasses import dataclass

try:
    import cv2
    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

try:
    import numpy as np
    _NP_AVAILABLE = True
except Exception:
    _NP_AVAILABLE = False

try:
    import sounddevice as sd
    _SD_AVAILABLE = True
except Exception:
    _SD_AVAILABLE = False

from heal_o.camera import _open_robot_camera, ROBOT_CAMERA_INDEX
from heal_o import face_recog
from heal_o import preview
from heal_o import meds
from heal_o import audio as audio_mod
from heal_o import reminders as reminders_mod


# ---- Tuning knobs --------------------------------------------------------
PRESENCE_POLL_SEC = 2.5           # how often to RUN face recognition (heavy)
STABLE_PRESENCE_FRAMES = 3        # consecutive sightings before firing
PRE_SPEAK_PAUSE_SEC = 0.5         # beat between chime and speech
CAMERA_RELEASE_CHECK_SEC = 0.3    # poll the camera-busy event this often

# Phase 5b: stranger greeting tunables
STRANGER_GREETING = (
    "Hello, I do not recognise you. If you need help, please ask a "
    "medical professional."
)
STRANGER_COOLDOWN_SEC = 300.0     # don't re-greet the same stranger for 5 min

# Phase 5c (preview window): live "what the robot sees" feed
PREVIEW_WINDOW = "Heal-O: what the robot sees"
PREVIEW_FPS = 10                  # display rate; face detection runs less often
PREVIEW_FRAME_INTERVAL = 1.0 / PREVIEW_FPS
# --------------------------------------------------------------------------


def _interval_factor():
    """Reminder-interval multiplier. 1.0 = short demo intervals,
    20.0 = realistic. Canonical source: heal_o.config.REMINDER_FACTOR
    (env: HEAL_O_REMINDER_FACTOR)."""
    from heal_o import config
    return config.REMINDER_FACTOR


@dataclass
class Reminder:
    name: str
    message: str
    base_interval_sec: float  # short demo interval; multiplied by HEAL_O_REMINDER_FACTOR
    last_fired: float = 0.0
    enabled: bool = True

    @property
    def interval_sec(self):
        return self.base_interval_sec * _interval_factor()

    def due(self, now):
        return self.enabled and (now - self.last_fired >= self.interval_sec)


# Demo-friendly defaults. For production-ish use, set
# HEAL_O_REMINDER_FACTOR=20 (so hydration becomes ~20 min, etc.).
DEFAULT_REMINDERS = [
    Reminder(
        "hydration",
        "I noticed you're around. It might be a good time to drink some "
        "water. A small glass would be good for your health.",
        base_interval_sec=60.0,
    ),
    Reminder(
        "posture",
        "Quick reminder to check your posture. Try sitting up straight, "
        "shoulders relaxed, and rest your eyes for a moment.",
        base_interval_sec=90.0,
    ),
    # The medicine reminder is now per-user, scheduled, and acknowledged
    # via heal_o/meds.py + the _run_med_dialog() flow below -- it is NOT
    # part of this generic interval-based list anymore.
]


# ---- Chime (same shape as robot.py's chime, kept local to avoid import) --
def _chime():
    """Soft attention-getting tone before speaking a reminder."""
    if not (_SD_AVAILABLE and _NP_AVAILABLE):
        return
    sr = 22050
    duration = 0.20
    t = np.linspace(0.0, duration, int(sr * duration),
                    endpoint=False, dtype=np.float32)
    # Two-tone "ding": 880 Hz for the first half, 1175 Hz for the second.
    half = len(t) // 2
    tone = np.zeros_like(t)
    tone[:half] = np.sin(2 * np.pi * 880 * t[:half]) * 0.20
    tone[half:] = np.sin(2 * np.pi * 1175 * t[half:]) * 0.20
    fade = max(1, int(sr * 0.01))
    tone[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    tone[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    try:
        sd.play(tone, sr, blocking=False)
    except Exception:
        pass


class AmbientLoop:
    """Background presence detector + reminder scheduler."""

    def __init__(self, reminders=None, camera_busy_event=None,
                 speak_lock=None, speak_fn=None, mic_busy_event=None):
        self.reminders = list(reminders or DEFAULT_REMINDERS)
        self.camera_busy = camera_busy_event or threading.Event()
        # mic_busy is set when this loop wants the mic (e.g. to listen
        # for the user's answer in a medicine dialog). robot.py's
        # wake-listener cooperatively pauses while it's set.
        self.mic_busy = mic_busy_event or threading.Event()
        self.speak_lock = speak_lock or threading.Lock()
        self.stop = threading.Event()
        self._speak_fn = speak_fn
        self._cap = None
        self._face_cascade = None
        self._stable_count = 0
        # Phase 5b state
        self._enrolled = face_recog.load_enrolled() \
            if face_recog.is_available() else {}
        self._last_stranger_greeting = 0.0

    def _safe_speak(self, text):
        """Speak under the global speech lock with the polite chime+pause."""
        if self._speak_fn is None:
            print(f"[ambient] would say (no speak_fn): {text}")
            return
        with self.speak_lock:
            print(f"[ambient] reminder firing: {text}")
            _chime()
            time.sleep(PRE_SPEAK_PAUSE_SEC)
            self._speak_fn(text)

    def _ensure_camera(self):
        """Acquire the camera handle + face cascade. Return True on success."""
        if not _CV2_AVAILABLE:
            return False
        if self._cap is None:
            self._cap = _open_robot_camera(ROBOT_CAMERA_INDEX)
        if self._cap is None or not self._cap.isOpened():
            return False
        if self._face_cascade is None:
            import os as _os
            path = _os.path.join(
                cv2.data.haarcascades,
                "haarcascade_frontalface_default.xml",
            )
            self._face_cascade = cv2.CascadeClassifier(path)
        return True

    def _release_camera(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _detect_in_frame(self, frame):
        """
        Identify presence in a frame ALREADY captured by the caller.

        Returns (state, face_rects) where state is one of:
            'no_face'   -- nobody visible
            'stranger'  -- face visible but not an enrolled user
            <name>      -- enrolled user matched (Phase 5b)
            'anyone'    -- legacy Phase 5a behaviour when no users enrolled
        """
        # Fast first pass with Haar -- skip the heavy encoding when no
        # face is in frame at all.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60),
        )
        if len(faces) == 0:
            return "no_face", []

        if face_recog.is_available() and self._enrolled:
            result = face_recog.identify_full(frame)
            state = result if result != "no_face" else "stranger"
        else:
            state = "anyone"
        return state, list(faces)

    # Note: drawing the preview overlay and showing the cv2 window live
    # in heal_o/preview.py. Ambient ONLY produces frames + state via
    # preview.push(); the main thread renders via preview.tick(). All
    # cv2 GUI work is therefore on a single thread.

    def _maybe_fire(self):
        """Pick the most-overdue reminder and fire it (one per call)."""
        now = time.time()
        due = [r for r in self.reminders if r.due(now)]
        if not due:
            return
        due.sort(key=lambda r: now - r.last_fired, reverse=True)
        chosen = due[0]
        chosen.last_fired = now
        self._safe_speak(chosen.message)

    def _broadcast_due_reminders(self):
        """Speak any one-time reminders whose time has arrived. Fires
        regardless of presence -- alarm semantics. Each reminder fires
        once and moves to the 'fired' list."""
        due = reminders_mod.due_now()
        for r in due:
            text = r.get("text", "your reminder")
            rid = r.get("id")
            self._safe_speak(f"Hey, just a reminder: {text}.")
            if rid:
                reminders_mod.mark_fired(rid)

    def _maybe_greet_stranger(self):
        """Greet a stranger once, then cool down for STRANGER_COOLDOWN_SEC."""
        now = time.time()
        if now - self._last_stranger_greeting < STRANGER_COOLDOWN_SEC:
            return
        self._last_stranger_greeting = now
        self._safe_speak(STRANGER_GREETING)

    # ---- Phase 5e: scheduled medicine + acknowledgment dialog ----------
    # Word-boundary regex so "now" doesn't match "no" and "haven't" parses
    # cleanly. Order: snooze first, then strong "I took it" verbs (which
    # trump a leading "no thanks"), then no, then weak yes.
    _SNOOZE_RX = re.compile(
        r"\b(snooze|later|minute|minutes|wait|remind)\b"
    )
    _STRONG_YES_RX = re.compile(
        r"\b(taken|took|done|already|did|finished)\b"
    )
    _NO_RX = re.compile(
        r"\b(no|not|haven't|havent|haven|skip|skipping)\b"
    )
    _YES_RX = re.compile(
        r"\b(yes|yeah|yep|yup|yea|sure|of course)\b"
    )

    def _parse_med_response(self, text):
        """Classify the user's spoken answer. Returns 'yes' / 'no' /
        'snooze' / 'unknown'.

        Order matters: snooze first, then any negation cue (so
        "haven't taken" reads as NO, not pulled toward YES by "taken"),
        then YES affirmations. This favors safety: if user negates,
        we trust the negation."""
        if not text:
            return "unknown"
        lc = text.lower()
        if self._SNOOZE_RX.search(lc):
            return "snooze"
        if self._NO_RX.search(lc):
            return "no"
        if self._STRONG_YES_RX.search(lc):
            return "yes"
        if self._YES_RX.search(lc):
            return "yes"
        return "unknown"

    def _run_med_dialog(self, user_name, med):
        """Reminder + acknowledgment for one due medicine.

        Coordinates with the wake-word listener via mic_busy so we don't
        contend for the microphone. Speaks the prompt, listens once for
        the answer, updates the Medicine state, and speaks a closer.
        """
        # Claim the mic. The wake-listener returns 'mic_busy' on its next
        # poll and the main loop pauses until we clear this.
        self.mic_busy.set()
        try:
            # Brief settle so the wake-listener's RawInputStream closes.
            time.sleep(0.4)

            pretty_user = user_name.capitalize() if user_name else "there"
            note_clause = f" {med.notes}." if med.notes else ""
            prompt = (
                f"Hey {pretty_user}, this is a friendly reminder for your "
                f"{med.name}.{note_clause} Did you take it yet?"
            )
            self._safe_speak(prompt)
            med.mark_reminded()

            # Listen for one answer (up to 8s, 1.5s silence-to-end).
            try:
                answer = audio_mod.listen_once(max_seconds=8.0)
            except Exception as e:
                print(f"[ambient] med dialog mic error: {e}")
                answer = None

            print(f"[ambient] med-dialog heard: {answer!r}")
            kind = self._parse_med_response(answer)

            if kind == "yes":
                med.mark_taken()
                self._safe_speak(
                    f"Great. I have marked your {med.name} as taken."
                )
            elif kind == "snooze":
                med.snooze(10 * 60)
                self._safe_speak(
                    "Okay, I will check in again in about ten minutes."
                )
            elif kind == "no":
                med.snooze(5 * 60)
                self._safe_speak(
                    "No problem. Please take it soon. I will remind you "
                    "again shortly. If anything feels wrong, please ask "
                    "a medical professional."
                )
            else:
                # Unrecognised / silent -- soft snooze and try again later.
                med.snooze(5 * 60)
                self._safe_speak(
                    "I did not catch that. I will check in again soon."
                )
        finally:
            self.mic_busy.clear()

    def run(self):
        """Run forever (until stop is set). Call from a thread."""
        factor = _interval_factor()
        if self._enrolled:
            print(f"[ambient] presence-aware reminders ON "
                  f"(interval factor {factor}x, "
                  f"enrolled users: {sorted(self._enrolled.keys())}).")
        else:
            print(f"[ambient] presence-aware reminders ON "
                  f"(interval factor {factor}x, no enrolled users -- "
                  f"reminders fire for any face).")
        for r in self.reminders:
            print(f"[ambient]   {r.name:9s} every ~{r.interval_sec:.0f}s")

        if preview.is_enabled():
            print(f"[ambient] preview window will display from the "
                  f"main thread (disable with HEAL_O_NO_PREVIEW=1).")

        try:
            just_released = False
            last_face_check = 0.0
            last_state = "no_face"
            last_face_rects = []

            while not self.stop.is_set():
                # Cooperative camera release: another component owns it.
                if self.camera_busy.is_set():
                    self._release_camera()
                    self._stable_count = 0
                    just_released = True
                    while (not self.stop.is_set()
                           and self.camera_busy.is_set()):
                        time.sleep(CAMERA_RELEASE_CHECK_SEC)
                    continue

                # After a busy period, the V4L2 device can be flaky for a
                # moment. Give it a beat before re-acquiring.
                if just_released:
                    time.sleep(0.6)
                    just_released = False
                    last_face_check = 0.0  # force a fresh detection

                if not self._ensure_camera():
                    time.sleep(PRESENCE_POLL_SEC * 4)
                    continue

                # Grab one frame at preview rate.
                ok, frame = self._cap.read()
                if not ok:
                    time.sleep(PREVIEW_FRAME_INTERVAL)
                    continue

                # Phase 5g: one-time reminders fire on a clock, not on
                # presence. Check every loop iteration so the user gets
                # the alarm even if they aren't in front of the camera.
                try:
                    self._broadcast_due_reminders()
                except Exception as e:
                    print(f"[ambient] reminder broadcast error: {e}")

                # Run heavy face detection only every PRESENCE_POLL_SEC.
                now = time.time()
                if now - last_face_check >= PRESENCE_POLL_SEC:
                    last_face_check = now
                    try:
                        last_state, last_face_rects = \
                            self._detect_in_frame(frame)
                    except Exception as e:
                        print(f"[ambient] presence-detection error: {e}")
                        last_state, last_face_rects = "no_face", []

                    # Apply state machine to the fresh detection
                    if last_state == "no_face":
                        self._stable_count = 0
                    elif last_state == "stranger":
                        self._stable_count = 0
                        self._maybe_greet_stranger()
                    else:
                        self._stable_count += 1
                        if self._stable_count >= STABLE_PRESENCE_FRAMES:
                            # Phase 5e: per-user scheduled meds win over
                            # the generic hydration/posture reminders.
                            # When face recognition is off ('anyone'),
                            # fall back to the "default" key so meds
                            # added via SCHEDULE before anyone is
                            # enrolled still fire for any visible face.
                            recognized = (last_state
                                          if last_state != "anyone"
                                          else None)
                            storage_key = recognized or "default"
                            due_meds = meds.SCHEDULE.due_for(storage_key)
                            if due_meds:
                                self._run_med_dialog(recognized,
                                                     due_meds[0])
                            else:
                                self._maybe_fire()

                # Push to the preview module; the MAIN thread renders.
                # All cv2 GUI calls happen there, sidestepping HighGUI's
                # thread-unsafety entirely.
                preview.push(frame, last_state, last_face_rects)

                # Pace at preview FPS, but wake immediately on busy.
                self.camera_busy.wait(timeout=PREVIEW_FRAME_INTERVAL)
        finally:
            self._release_camera()
            print("[ambient] stopped.")
