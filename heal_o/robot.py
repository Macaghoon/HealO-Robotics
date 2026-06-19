"""
robot.py
Heal-O always-on robot loop (Phase 4a).

Continuously streams audio through Vosk looking for a wake word, with
a keyboard fallback (Enter on the terminal) so a demo never gets stuck
if the wake word fails to register.

Wake words: 'Heal-O' is not a real English word, so Vosk's small en-us
model frequently transcribes it as 'hello', 'halo', 'heelo', 'hey heal',
or 'yellow'. We accept a small set of close-matches by design -- this
is the school-demo trade-off: occasional false positives in exchange
for high recall on the intended word.

Scope of this file (Phase 4a):
  - Wake (voice or Enter)
  - Speak "Yes?"
  - Capture one command via the existing audio.listen_once()
  - Print + echo the command (no dispatch)
  - Loop

Phase 4b will replace the echo with intent parsing + dispatch
(camera / live burn check / LLM Q&A).

Run with:
    conda activate heal_o
    python -m heal_o.robot
"""

import json
import queue
import re
import select
import sys
import threading
import time

try:
    import numpy as np
    import sounddevice as sd
    import vosk
    _AUDIO_DEPS = True
except Exception:
    _AUDIO_DEPS = False

from heal_o.speech import speak as _raw_speak
from heal_o.audio import (
    SAMPLE_RATE,
    _load_model,
    is_available,
    listen_once,
)
from heal_o import llm
from heal_o.live_burn import run_live_burn_check
from heal_o.ambient import AmbientLoop
from heal_o import preview
from heal_o import memory
from heal_o import meds as meds_mod
from heal_o import reminders
from heal_o import timeparse
from heal_o.audio import listen_once as _stt_listen
from heal_o.ambient import AmbientLoop as _AmbientLoopRef  # for stop event in finally


# ---- Shared coordination primitives (Phase 5a) ---------------------------
# Same lock + event are passed into AmbientLoop, so:
#   - speak() calls from the robot and from ambient reminders never
#     overlap (audio would otherwise garble).
#   - When the robot needs the camera (e.g. CAMERA intent), it sets
#     CAMERA_BUSY -- the ambient loop releases its handle on its next
#     poll, freeing /dev/video* for live_burn.
SPEAK_LOCK = threading.Lock()
CAMERA_BUSY = threading.Event()
# Set by another component (e.g. the ambient medicine-acknowledgment dialog)
# when it needs to use the mic. The wake-word listener returns 'mic_busy'
# and the main loop pauses briefly. Same coordination pattern as CAMERA_BUSY.
MIC_BUSY = threading.Event()


def speak(text):
    """Lock-guarded speech. All robot speech goes through this."""
    with SPEAK_LOCK:
        _raw_speak(text)


# Wake variants. Vosk en-us mishears "Heal-O" as one of these.
# 'healer' / 'he healer' / 'hilo' added 2026-05-26 after observing
# the standard model frequently transcribes "Heal-O" as those strings
# during the ROS rollout.
WAKE_WORDS = (
    "heal o", "heal-o", "heelo", "heel o", "healo", "heel-o",
    "hello", "halo", "hey heal", "hey hello", "hey halo", "yellow",
    "healer", "he healer", "hilo", "heel low",
)

# Long-running streams build up state in Kaldi; we refresh every N seconds.
WAKE_SESSION_SEC = 60.0
COMMAND_MAX_SEC = 6.0

# ---- Chimes (Phase 4c) -----------------------------------------------------
# Short sine-wave tones to mark state transitions. Audible cues help the
# audience (and you) understand what the robot is doing without watching
# the console.
_CHIME_RATE = 22050


def _make_chime(freq, duration=0.12, volume=0.25):
    """Build a fade-in/out sine tone as a float32 numpy array."""
    if not _AUDIO_DEPS:
        return None
    t = np.linspace(0.0, duration, int(_CHIME_RATE * duration),
                    endpoint=False, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * freq * t).astype(np.float32) * volume
    fade = max(1, int(_CHIME_RATE * 0.01))
    tone[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    tone[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return tone


def chime(name):
    """Play a named chime. Silently does nothing if audio deps are missing."""
    if not _AUDIO_DEPS:
        return
    tones = {
        "wake":    _make_chime(1175),                              # high blip = "I heard you"
        "got_it":  _make_chime(659, duration=0.10, volume=0.20),   # softer mid = "got the command"
        "error":   _make_chime(220, duration=0.18, volume=0.20),   # low buzz = something off
    }
    t = tones.get(name)
    if t is None:
        return
    try:
        sd.play(t, _CHIME_RATE, blocking=False)
    except Exception:
        pass

# ---- Intent dispatch (Phase 4b) ----
# These are SUBSTRING matches, designed to be tolerant of Vosk's
# small-model transcription errors. Order matters: SLEEP and QUESTION
# starters are checked before CAMERA so "what is a burn" routes to the
# LLM instead of trying to open the camera.

SLEEP_WORDS = (
    "good night", "goodnight", "good bye", "goodbye", "see you",
    "thank you", "thanks", "go to sleep", "sleep", "shut down",
    "shutdown", "later", "bye",
    # NOTE: "stop" deliberately moved out -- it now collides with
    # FORGET ("stop reminding me about X"). The FORGET check runs first.
)

QUESTION_STARTERS = (
    "what", "how", "why", "when", "where", "who",
    "tell me", "explain", "do i", "should i", "can i",
    "is it", "is this", "are these",
)

# Hints that the user wants the robot to LOOK at something.
# Phrases require "this" / "my" / "here" to anchor the deictic reference
# (you're literally pointing at something to be looked at). Earlier we had
# bare "check my" / "look at" which false-positived on "check my phone"
# and "look at the news". CAMERA_WORDS still covers the medical-term path
# so "check my burn" routes correctly via "burn", not via "check my".
CAMERA_PHRASES = (
    "see this", "see my", "see your",
    "look at this", "look at my", "look here",
    "show you this", "show you my",
    "scan this", "scan my",
    "examine this", "examine my",
)
CAMERA_WORDS = (
    "burn", "wound", "injur", "skin", "red mark", "blister",
)

# Phase 5f -- voice memory and per-medicine off-switch.
REMEMBER_PATTERNS = (
    re.compile(r"^\s*(?:please\s+)?remember\s+(?:that\s+)?(.+?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*save\s+(?:that\s+)?(.+?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:make\s+a\s+)?note\s+(?:that\s+)?(.+?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*keep\s+in\s+mind\s+(?:that\s+)?(.+?)\s*$", re.IGNORECASE),
)

SCHEDULE_PATTERNS = (
    re.compile(r"^\s*remind\s+me\s+(?:to\s+|about\s+|at\s+)?(.+)$", re.IGNORECASE),
    re.compile(r"^\s*schedule\s+(.+)$", re.IGNORECASE),
    re.compile(r"^\s*set\s+(?:a\s+)?reminder\s+(?:for\s+|to\s+)?(.+)$", re.IGNORECASE),
    re.compile(r"^\s*add\s+(.+?)\s+to\s+my\s+(?:schedule|meds|medicine|reminders)\b", re.IGNORECASE),
    # "remember to take vitamin D at 8am" -- bears a time, so route to
    # SCHEDULE before REMEMBER catches the literal "remember ..." pattern.
    re.compile(r"^\s*(?:please\s+)?remember\s+to\s+(.+?)\s+(?:at|every|each)\s+(.+)$", re.IGNORECASE),
)

FORGET_PATTERNS = (
    re.compile(r"stop\s+reminding\s+me\s+(?:to\s+take\s+|about\s+)?(.+?)(?:\s+anymore)?\s*$", re.IGNORECASE),
    re.compile(r"stop\s+taking\s+(.+?)(?:\s+anymore)?\s*$", re.IGNORECASE),
    re.compile(r"i\s+(?:don'?t|do\s+not)\s+(?:want\s+to\s+)?take\s+(.+?)(?:\s+anymore)?\s*$", re.IGNORECASE),
    re.compile(r"i\s+(?:stopped|quit)\s+(?:taking\s+)?(.+?)\s*$", re.IGNORECASE),
    re.compile(r"i\s+no\s+longer\s+(?:take\s+)?(.+?)\s*$", re.IGNORECASE),
    re.compile(r"remove\s+(.+?)\s+from\s+(?:my\s+)?(?:schedule|meds|medicine|reminders)\s*$", re.IGNORECASE),
    re.compile(r"delete\s+(.+?)\s+from\s+(?:my\s+)?(?:schedule|meds|medicine|reminders)\s*$", re.IGNORECASE),
    # Phase 5h: cancel a one-time reminder, e.g. "cancel my five o'clock reminder"
    re.compile(r"cancel\s+(?:my\s+)?(.+?)\s+reminder\s*$", re.IGNORECASE),
    re.compile(r"cancel\s+(?:the\s+)?reminder\s+(?:to\s+|about\s+|for\s+)?(.+?)\s*$", re.IGNORECASE),
)

# Phase 5h: re-enable a previously-stopped medicine.
RESUME_PATTERNS = (
    re.compile(r"i('m|\s+am)\s+taking\s+(.+?)\s+again\s*$", re.IGNORECASE),
    re.compile(r"start\s+(?:reminding|reminders?|the\s+reminders?)\s+(?:me\s+)?(?:to\s+take\s+|for\s+|about\s+)?(.+?)\s+again\s*$", re.IGNORECASE),
    re.compile(r"re-?enable\s+(.+?)\s*$", re.IGNORECASE),
    re.compile(r"resume\s+(.+?)\s*$", re.IGNORECASE),
)

# Phase 5i: voice face enrollment. The "admin" prefix is OPTIONAL but
# encouraged -- it prevents a casual conversation containing "register"
# from triggering enrollment. The (?:\w+\s+){0,3} filler allows
# natural phrasings like "register a new face" or "enroll my new face".
REGISTER_PATTERNS = (
    re.compile(
        r"^\s*(?:admin\s+)?(?:register|enroll)\s+(?:\w+\s+){0,3}?face\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:admin\s+)?(?:remember|recognize|save)\s+my\s+face\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:admin\s+)?add\s+(?:a\s+)?new\s+user\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:admin\s+)?(?:register|enroll)\s+me\b",
        re.IGNORECASE,
    ),
)


def _is_register_command(command):
    for pat in REGISTER_PATTERNS:
        if pat.search(command):
            return True
    return False

_QA_SYSTEM_PROMPT = (
    "You are Heal-O, a friendly health-companion robot speaking aloud "
    "to a student. Answer the student's question in 1 to 3 short "
    "sentences, about 20 to 50 words.\n"
    "\n"
    "Rules:\n"
    "1. If the question is health, burn, or first-aid related, give a "
    "brief safe answer and always recommend a medical professional or "
    "doctor.\n"
    "2. If the question is general (e.g. 'what time is it', 'tell me a "
    "joke'), give a short friendly answer without medical claims.\n"
    "3. Never give specific medicine names or dosages.\n"
    "4. Use cautious words on medical topics: 'possible', 'might', "
    "'looks like'.\n"
    "5. Output ONLY the spoken reply -- no preamble, no bullet points, "
    "no quotation marks."
)


def _extract_forget_subject(command):
    """If the command matches a 'stop taking X' pattern, return X. Else None."""
    for pat in FORGET_PATTERNS:
        m = pat.search(command)
        if m:
            return m.group(1).strip()
    return None


def _extract_remember_text(command):
    """If the command matches a 'remember X' pattern, return X. Else None."""
    for pat in REMEMBER_PATTERNS:
        m = pat.search(command)
        if m:
            return m.group(1).strip()
    return None


def _is_schedule_command(command):
    """True if the command begins with a scheduling verb (remind me to /
    schedule / set a reminder / add X to my schedule)."""
    for pat in SCHEDULE_PATTERNS:
        if pat.search(command):
            return True
    return False


def _extract_resume_subject(command):
    """If the command matches a 're-enable a stopped medicine' pattern,
    return the medicine name. Else None."""
    for pat in RESUME_PATTERNS:
        m = pat.search(command)
        if m:
            # 'i am taking X again' has two groups; take the last.
            return m.group(m.lastindex).strip()
    return None


def parse_intent(command):
    """
    Classify the user's command into one of:
        'CAMERA' / 'QUESTION' / 'SLEEP' / 'REMEMBER' / 'FORGET' / 'UNKNOWN'.

    Order is important: FORGET runs before SLEEP because "stop reminding me
    about X" contains the substring "stop". REMEMBER runs before
    QUESTION/CAMERA so "remember I take vitamin C" doesn't route elsewhere.
    """
    if not command or not command.strip():
        return "UNKNOWN"
    c = command.lower().strip()

    if _is_register_command(c):
        return "REGISTER"
    if _extract_resume_subject(c):
        return "RESUME"
    if _extract_forget_subject(c):
        return "FORGET"
    if _is_schedule_command(c):
        return "SCHEDULE"
    if _extract_remember_text(c):
        return "REMEMBER"
    if any(w in c for w in SLEEP_WORDS):
        return "SLEEP"
    if any(c.startswith(q) for q in QUESTION_STARTERS):
        return "QUESTION"
    if any(p in c for p in CAMERA_PHRASES):
        return "CAMERA"
    if any(w in c for w in CAMERA_WORDS):
        return "CAMERA"
    if c:
        return "QUESTION"
    return "UNKNOWN"


def _ask_llm(question):
    """Single-turn Q&A. Includes the user's remembered facts + active
    medicines in the LLM context so the answer can draw on them
    ('what am I allergic to', 'what do I take in the morning')."""
    if not llm.is_available():
        return None

    # Build context from saved facts + active meds. Only included if
    # non-empty, to keep simple questions snappy.
    facts = memory.recall_all()
    # Heuristic: if only one user is enrolled, that's whose meds we list.
    active_meds = []
    if meds_mod.SCHEDULE.has_any_users():
        for user_key in meds_mod.SCHEDULE._users.keys():
            active_meds.extend(
                (user_key, m) for m in meds_mod.SCHEDULE.list_active(user_key)
            )

    context_lines = []
    if facts:
        context_lines.append("Things the user has told you to remember:")
        for f in facts:
            context_lines.append(f"  - {f}")
    if active_meds:
        context_lines.append("Current medicine schedule:")
        for user_key, m in active_meds:
            note = f" ({m.notes})" if m.notes else ""
            context_lines.append(
                f"  - {user_key}: {m.name} at {', '.join(m.times)}{note}"
            )

    if context_lines:
        prompt = (
            "Use the following context if relevant; otherwise answer "
            "normally.\n\n"
            + "\n".join(context_lines)
            + f"\n\nUser's question: {question}"
        )
    else:
        prompt = question

    reply = llm.generate(prompt, system=_QA_SYSTEM_PROMPT)
    if reply:
        reply = reply.strip().strip('"').strip("'").strip()
    return reply


def _ask_with_mic(prompt_text, max_seconds=6.0):
    """Speak a prompt and listen for one reply (~6 s). Returns the text
    or None. Caller is responsible for holding MIC_BUSY around the
    enclosing dialog so the wake-listener cooperatively pauses."""
    speak(prompt_text)
    try:
        return _stt_listen(max_seconds=max_seconds)
    except Exception as e:
        print(f"[robot] mic listen failed: {e}")
        return None


def _is_affirmative(text):
    if not text:
        return False
    return bool(re.search(
        r"\b(yes|yeah|yep|correct|right|sure|confirm|sounds good|please do)\b",
        text.lower(),
    ))


def _is_daily_choice(text):
    if not text:
        return False
    return bool(re.search(r"\b(daily|every day|medicine|med|recurring)\b",
                          text.lower()))


def _is_once_choice(text):
    if not text:
        return False
    return bool(re.search(
        r"\b(once|one\s?time|today|just|single)\b", text.lower(),
    ))


def _handle_schedule(command):
    """SCHEDULE intent: LLM-extract action + time, ask read-back,
    then route to meds.json (daily) or reminders.json (one-time)."""
    MIC_BUSY.set()
    try:
        # Pull in any external edits to meds.json before we mutate +
        # save, so a hand-edit between sessions is not overwritten.
        meds_mod.SCHEDULE._maybe_reload()

        speak("Let me think for a moment.")
        parsed = timeparse.extract_schedule(command)
        if parsed is None or parsed.get("fire_at") is None:
            speak("I could not catch the time for that. "
                  "Please try saying it again with a specific time.")
            return

        action = parsed["action"]
        fire_at = parsed["fire_at"]
        human = timeparse.humanize_time(fire_at)
        ampm_was_specified = parsed["ampm_was_specified"]

        # Read-back. Skip the AM/PM clarifier when user was explicit.
        if ampm_was_specified:
            confirm = _ask_with_mic(
                f"Got it. {action.capitalize()} at {human}. "
                "Is that right?"
            )
        else:
            # Rule (b): we picked the next future occurrence, but tell
            # the user our choice so they can correct.
            confirm = _ask_with_mic(
                f"Got it. {action.capitalize()} at {human}. "
                "Is that right?"
            )

        print(f"[robot] schedule confirm heard: {confirm!r}")
        if not _is_affirmative(confirm):
            speak("Okay, please try again with the correct time.")
            return

        # Decide: daily medicine or one-time reminder?
        frequency = parsed["frequency"]
        if frequency == "unknown":
            answer = _ask_with_mic(
                "Is this a daily medicine, or a one-time reminder?"
            )
            print(f"[robot] daily/once heard: {answer!r}")
            if _is_daily_choice(answer):
                frequency = "daily"
            elif _is_once_choice(answer):
                frequency = "once"
            else:
                # Safer default: one-time (less risk of polluting schedule).
                frequency = "once"
                speak("I will treat this as a one-time reminder. "
                      "You can change it later by editing meds.json.")

        if frequency == "daily":
            # Ask for optional notes
            note_ans = _ask_with_mic(
                "Any notes, like with food? Say no to skip."
            )
            print(f"[robot] notes heard: {note_ans!r}")
            notes = ""
            if note_ans and not re.search(
                r"\b(no|none|skip|nope|no thanks)\b", note_ans.lower()
            ):
                notes = note_ans.strip()

            # Append to meds.json
            time_str = f"{fire_at.hour:02d}:{fire_at.minute:02d}"
            user_key = (next(iter(meds_mod.SCHEDULE._users.keys()), None)
                        or "default")
            entry = {
                "name": action,
                "times": [time_str],
                "min_spacing_hours": 0,
                "notes": notes,
            }
            meds_mod.SCHEDULE._users.setdefault(user_key, []).append(
                meds_mod.Medicine(
                    name=action, times=[time_str],
                    min_spacing_hours=0, notes=notes,
                )
            )
            meds_mod.SCHEDULE._save_to_disk()
            speak(f"Added {action} at {time_str} to your daily schedule. "
                  "If anything changes, please ask a medical professional.")
        else:
            # One-time reminder
            reminders.add(action, fire_at)
            speak(f"Okay. I will remind you to {action} at {human}.")
    finally:
        MIC_BUSY.clear()


def _handle_remember(command):
    """Extract the fact and persist it."""
    text = _extract_remember_text(command)
    if not text:
        speak("I am not sure what you would like me to remember. "
              "Please ask a medical professional if you need help.")
        return
    if memory.remember(text):
        speak(f"Okay, I will remember: {text}.")
    else:
        speak("Sorry, I could not save that just now.")


def _handle_forget(command):
    """Disable the named medicine, OR cancel a matching one-time reminder."""
    subject = _extract_forget_subject(command)
    if not subject:
        speak("I am not sure which one to stop. Please try again with the name.")
        return

    # Try the medicine schedule first (more common case).
    found_user = None
    found_med = None
    if meds_mod.SCHEDULE.has_any_users():
        for user_key in meds_mod.SCHEDULE._users.keys():
            m = meds_mod.SCHEDULE.find(user_key, subject)
            if m is not None:
                found_user, found_med = user_key, m
                break
            for cand in meds_mod.SCHEDULE._users[user_key]:
                if subject.lower() in cand.name.lower() or \
                   cand.name.lower() in subject.lower():
                    found_user, found_med = user_key, cand
                    break
            if found_med:
                break

    if found_med:
        meds_mod.SCHEDULE.disable_medicine(found_user, found_med.name)
        speak(f"Okay, I will stop reminding you about {found_med.name}. "
              "If anything changes, please ask a medical professional.")
        return

    # No matching med -- try one-time reminders (Phase 5h).
    cancelled = reminders.cancel_matching(subject)
    if cancelled:
        plural = "reminder" if cancelled == 1 else "reminders"
        speak(f"Cancelled {cancelled} one-time {plural} matching {subject}.")
        return

    speak(f"I do not see {subject} in your schedule or reminders. "
          "If you need help, please ask a medical professional.")


def _handle_resume(command):
    """Re-enable a previously-stopped medicine."""
    subject = _extract_resume_subject(command)
    if not subject:
        speak("I am not sure which medicine to resume.")
        return

    found_user = None
    found_med = None
    if meds_mod.SCHEDULE.has_any_users():
        for user_key in meds_mod.SCHEDULE._users.keys():
            for cand in meds_mod.SCHEDULE._users[user_key]:
                if (subject.lower() in cand.name.lower()
                        or cand.name.lower() in subject.lower()):
                    found_user, found_med = user_key, cand
                    break
            if found_med:
                break

    if not found_med:
        speak(f"I do not see {subject} in your schedule. "
              "Try saying 'remind me to take {subject} at TIME' to add it.")
        return

    meds_mod.SCHEDULE.enable_medicine(found_user, found_med.name)
    speak(f"Okay, I will start reminding you about {found_med.name} again. "
          "Please follow what your medical professional has advised.")


def handle_command(command):
    """Dispatch the command to the right Heal-O behavior."""
    intent = parse_intent(command)
    print(f"[robot] Intent: {intent}")

    if intent == "SLEEP":
        speak("Okay, I will rest. Call me anytime.")
        return

    if intent == "REMEMBER":
        _handle_remember(command)
        return

    if intent == "SCHEDULE":
        _handle_schedule(command)
        return

    if intent == "FORGET":
        _handle_forget(command)
        return

    if intent == "RESUME":
        _handle_resume(command)
        return

    if intent == "CAMERA":
        speak("Let me have a look. Hold the area in front of the camera.")
        # Tear down the preview window on this (main) thread before the
        # burn check opens its own cv2 window -- single-thread cv2 GUI.
        preview.close()
        CAMERA_BUSY.set()
        try:
            time.sleep(0.8)   # let ambient release the V4L2 device
            run_live_burn_check(speak_fn=speak)
        finally:
            CAMERA_BUSY.clear()
        return

    if intent == "QUESTION":
        speak("Let me think.")
        answer = _ask_llm(command)
        if answer:
            speak(answer)
        else:
            speak("I am sorry, I cannot answer that right now. "
                  "Please ask a medical professional.")
        return

    # UNKNOWN
    speak("Sorry, I did not catch that.")

_WAKE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in WAKE_WORDS) + r")\b"
)


def _contains_wake(text):
    """Word-boundary check so 'halloween' doesn't match 'halo'."""
    return bool(text) and bool(_WAKE_PATTERN.search(text.lower()))


def _stdin_has_data():
    """Non-blocking poll for keyboard input."""
    try:
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        return bool(ready)
    except Exception:
        return False


def _drain_stdin():
    """Consume any pending stdin lines so old input doesn't trigger us."""
    while _stdin_has_data():
        try:
            sys.stdin.readline()
        except Exception:
            break


def listen_for_wake(timeout=WAKE_SESSION_SEC):
    """
    Stream from the mic until a wake word is detected, the user presses
    Enter, or the timeout fires.

    Returns one of:
        'wake'         -- wake word heard
        'keypress'     -- Enter pressed
        'timeout'      -- session expired (caller should just loop again)
        'unavailable'  -- STT or mic unavailable; stop trying
        'error'        -- recoverable error; caller can retry
    """
    if not _AUDIO_DEPS or not is_available():
        return "unavailable"

    _drain_stdin()
    model = _load_model()
    rec = vosk.KaldiRecognizer(model, SAMPLE_RATE)
    q_audio = queue.Queue()

    def _cb(indata, frames, time_info, status):
        q_audio.put(bytes(indata))

    start = time.time()
    try:
        with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1,
                               dtype="int16", blocksize=8000,
                               callback=_cb):
            while time.time() - start < timeout:
                # Render the latest ambient frame on the main thread.
                # Cheap (~1 ms) and keeps the preview window responsive
                # without ever calling cv2.imshow off-thread.
                preview.tick()

                # Yield the mic if another component (e.g. the ambient
                # medicine dialog) needs to listen for the user.
                if MIC_BUSY.is_set():
                    return "mic_busy"

                # Keypress takes priority -- check between audio chunks.
                if _stdin_has_data():
                    _drain_stdin()
                    return "keypress"

                try:
                    data = q_audio.get(timeout=0.1)
                except queue.Empty:
                    continue

                if rec.AcceptWaveform(data):
                    text = json.loads(rec.Result()).get("text", "")
                    if _contains_wake(text):
                        print(f"[wake] final: {text!r}")
                        return "wake"
                else:
                    partial = json.loads(rec.PartialResult()).get("partial", "")
                    if _contains_wake(partial):
                        print(f"[wake] partial: {partial!r}")
                        return "wake"
        return "timeout"
    except Exception as e:
        print(f"[robot] wake-listener error: {e}")
        return "error"


def run_robot():
    """Always-on event loop. Ctrl-C to stop."""
    print("=" * 56)
    print("  Heal-O always-on mode")
    print("  Wake: say 'Heal-O' (or 'hello' / 'halo' / ...)")
    print("        or press ENTER on this terminal for manual wake.")
    print("  Ctrl-C to stop.")
    print("=" * 56)

    if not is_available():
        print("[robot] STT not available -- cannot run robot mode.")
        print("        Check Vosk install and the model folder.")
        return

    # Pre-warm the LLM so the first QUESTION-intent reply isn't laggy.
    # Speak around it so the user isn't staring at a silent startup
    # during the ~30 s first-load.
    if llm.is_available():
        speak("I am getting ready. One moment.")
        llm.warm_up()
    else:
        print("[robot] Ollama not reachable -- Q&A intent will say "
              "a polite fallback.")

    # Start the ambient awareness thread (Phase 5a). It uses the same
    # speak lock and camera-busy event so it cooperates with the wake
    # loop. Reminders fire when a face is seen for STABLE_PRESENCE_FRAMES
    # consecutive polls. Set HEAL_O_REMINDER_FACTOR=20 to use realistic
    # (20+ min) intervals instead of demo-short ones.
    ambient = AmbientLoop(
        camera_busy_event=CAMERA_BUSY,
        speak_lock=SPEAK_LOCK,
        speak_fn=_raw_speak,
        mic_busy_event=MIC_BUSY,
    )
    ambient_thread = threading.Thread(target=ambient.run, daemon=True)
    ambient_thread.start()

    speak("Hi, I am Heal-O. Call me when you need me, or press Enter.")

    try:
        while True:
            print("[STANDBY] listening for wake word...")
            trigger = listen_for_wake()

            if trigger == "unavailable":
                print("[robot] STT became unavailable; exiting.")
                return
            if trigger == "error":
                chime("error")
                time.sleep(1)
                continue
            if trigger == "timeout":
                # Quiet refresh -- no speech, just rebuild the listener.
                continue
            if trigger == "mic_busy":
                # Ambient is running a dialog; give it room then resume.
                while MIC_BUSY.is_set() and not ambient.stop.is_set():
                    time.sleep(0.2)
                continue

            print(f"[WAKE] trigger: {trigger}")
            chime("wake")
            speak("Yes?")

            print(f"[LISTENING] command (up to {COMMAND_MAX_SEC:.0f}s)...")
            command = listen_once(max_seconds=COMMAND_MAX_SEC)
            if not command:
                chime("error")
                speak("Sorry, I did not catch that.")
                continue

            print(f"[COMMAND] {command!r}")
            chime("got_it")

            try:
                handle_command(command)
            except Exception as e:
                # Demo safety net: a handler crash must not kill the loop.
                print(f"[robot] handler error: {e}")
                chime("error")
                speak("Something went wrong. Let's try again.")

    except KeyboardInterrupt:
        print("\n[robot] Shutting down.")
        ambient.stop.set()
        speak("Goodbye.")


if __name__ == "__main__":
    run_robot()
