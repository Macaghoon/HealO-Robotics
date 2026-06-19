"""
config.py
Heal-O hardware + environment config (one source of truth).

What lives here:
  - PROJECT_ROOT path (used to be recomputed in 5+ modules)
  - Hardware-specific constants that change when moving to robot hw
    (camera index, model paths, voice name, Ollama model)
  - Env-var-derived knobs, parsed once

What does NOT live here:
  - Per-module tuning knobs (e.g. STABILITY_WINDOW, LOW_CONFIDENCE) --
    they stay in the module that owns the behaviour, since changing
    them is a domain decision, not a hardware/portability decision.

Modules import the constants they need; older direct constants in
camera.py / audio.py / speech.py / llm.py are kept as re-exports of
the canonical names here, so existing `from heal_o.camera import
ROBOT_CAMERA_INDEX` continues to work.
"""

import os


# --- Filesystem ----------------------------------------------------------
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
MODELS_DIR = os.path.join(PROJECT_ROOT, "Robotic_models")
ENROLLED_DIR = os.path.join(PROJECT_ROOT, "enrolled_users")
CAPTURES_DIR = os.path.join(PROJECT_ROOT, "captures")
DEMO_IMAGES_DIR = os.path.join(PROJECT_ROOT, "demo_images")
MEDS_JSON = os.path.join(PROJECT_ROOT, "meds.json")
NOTES_JSON = os.path.join(PROJECT_ROOT, "notes.json")
REMINDERS_JSON = os.path.join(PROJECT_ROOT, "reminders.json")


# --- Camera --------------------------------------------------------------
# cv2.VideoCapture index. Logitech C270 sits at /dev/video2 on the rig.
# Change this when moving to different hardware.
ROBOT_CAMERA_INDEX = 2
# USB vendor:product fragment checked against /sys/class/video4linux/...
# so a wrong index doesn't silently fall through to the laptop camera.
ROBOT_CAMERA_NAME_HINT = "046d:0825"


# --- Speech-to-text (Vosk) -----------------------------------------------
VOSK_DIR = os.path.join(MODELS_DIR, "vosk")
# First model that exists wins. Standard en-us-0.22 is ~2x better WER
# than the small fallback but ~30x larger on disk.
VOSK_MODEL_CANDIDATES = [
    "vosk-model-en-us-0.22",
    "vosk-model-en-us-0.42-gigaspeech",
    "vosk-model-small-en-us-0.15",
]


# --- Text-to-speech (Piper) ----------------------------------------------
PIPER_DIR = os.path.join(MODELS_DIR, "piper")
# HEAL_O_PIPER_VOICE env var swaps voices without code change.
PIPER_VOICE = os.environ.get("HEAL_O_PIPER_VOICE", "en_US-lessac-medium")
PIPER_MODEL_PATH = os.path.join(PIPER_DIR, f"{PIPER_VOICE}.onnx")


# --- LLM (Ollama) --------------------------------------------------------
OLLAMA_BASE = os.environ.get("HEAL_O_OLLAMA_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("HEAL_O_OLLAMA_MODEL", "llama3.1:8b")
# CPU inference of an 8B model is slow. The timeout has to cover both
# (a) a normal warm response (~5-15 s) and (b) the worst-case cold
# start where Ollama needs to load the 4.6 GB model from disk
# (~30 s on this rig). 60 s gives us margin for both.
OLLAMA_TIMEOUT_SEC = 60
# Tell Ollama to keep the model in RAM for this long after each call,
# preventing the 5-min-idle eviction that causes cold reloads
# mid-demo. "30m" handles long demo sessions; set to "-1" to pin
# forever (more RAM but fastest).
OLLAMA_KEEP_ALIVE = os.environ.get("HEAL_O_OLLAMA_KEEP_ALIVE", "30m")


# --- Runtime knobs (env-var driven) --------------------------------------
def _float_env(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Multiplier on ambient reminder intervals. 1.0 = demo-short (~60s);
# 20.0 = realistic (~20 min). Read at module import so changes need
# a restart, matching the existing behaviour.
REMINDER_FACTOR = max(0.1, _float_env("HEAL_O_REMINDER_FACTOR", 1.0))

# True disables the libjpeg fd-2 redirect in live mode (lets warnings
# through for debugging).
KEEP_STDERR = os.environ.get("HEAL_O_KEEP_STDERR") == "1"

# True disables the "what the robot sees" preview window.
NO_PREVIEW = os.environ.get("HEAL_O_NO_PREVIEW") == "1"
