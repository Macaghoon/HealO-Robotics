"""
audio.py
Heal-O speech-to-text (Phase 3).

Uses Vosk (offline STT) with the small English model. Returns transcribed
text from a single utterance: records from the default microphone until
silence is detected (or a hard timeout), then returns whatever it heard.

Demo-safe: if Vosk/sounddevice aren't installed, or no mic is available,
listen_once() returns None and the conversation loop falls back to
ending the dialog gracefully.
"""

import json
import os
import queue
import time

try:
    import sounddevice as sd
    _SD_AVAILABLE = True
except Exception:
    _SD_AVAILABLE = False

try:
    import vosk
    _VOSK_AVAILABLE = True
except Exception:
    _VOSK_AVAILABLE = False


SAMPLE_RATE = 16000
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Pick the first Vosk model that exists. Standard (en-us-0.22, ~1.8 GB) is
# preferred; falls back to the small one (~50 MB) if it isn't present.
_VOSK_DIR = os.path.join(_PROJECT_ROOT, "Robotic_models", "vosk")
_VOSK_CANDIDATES = [
    "vosk-model-en-us-0.22",          # standard, ~2x better WER
    "vosk-model-en-us-0.42-gigaspeech",  # alt: GigaSpeech-trained
    "vosk-model-small-en-us-0.15",    # original small fallback
]
MODEL_PATH = next(
    (os.path.join(_VOSK_DIR, n) for n in _VOSK_CANDIDATES
     if os.path.isdir(os.path.join(_VOSK_DIR, n))),
    os.path.join(_VOSK_DIR, _VOSK_CANDIDATES[-1]),  # last-resort default
)

# Tuning knobs
MAX_LISTEN_SEC = 8.0       # hard cap on total recording time
SILENCE_AFTER_SPEECH = 1.5 # stop this many seconds after the last speech
INITIAL_WAIT_SEC = 4.0     # give the user this long to start speaking

_model = None  # cache the loaded model


def is_available():
    """True if STT can run on this machine."""
    return (_SD_AVAILABLE and _VOSK_AVAILABLE
            and os.path.isdir(MODEL_PATH))


def _diagnose_unavailable():
    """Print a clear reason why STT isn't usable."""
    if not _SD_AVAILABLE:
        print("[audio] sounddevice not installed. Run: pip install sounddevice")
    if not _VOSK_AVAILABLE:
        print("[audio] vosk not installed. Run: pip install vosk")
    if not os.path.isdir(MODEL_PATH):
        print(f"[audio] Vosk model not found at {MODEL_PATH}")
        print("[audio] Download with:")
        print("  cd Robotic_models/vosk")
        print("  wget https://alphacephei.com/vosk/models/"
              "vosk-model-small-en-us-0.15.zip")
        print("  unzip vosk-model-small-en-us-0.15.zip")


def _load_model():
    """Load the Vosk model once and cache it."""
    global _model
    if _model is None:
        # Vosk is chatty on stderr at load time -- quiet it.
        vosk.SetLogLevel(-1)
        _model = vosk.Model(MODEL_PATH)
    return _model


def listen_once(max_seconds=MAX_LISTEN_SEC,
                silence_after=SILENCE_AFTER_SPEECH,
                initial_wait=INITIAL_WAIT_SEC):
    """
    Listen for one utterance and return the transcribed text (lower-cased,
    stripped). Returns None if STT is unavailable or nothing was heard.

    The function returns as soon as:
      - max_seconds total have elapsed, OR
      - the user has spoken at least one word AND has been silent for
        `silence_after` seconds, OR
      - the user said nothing for `initial_wait` seconds.
    """
    if not is_available():
        _diagnose_unavailable()
        return None

    model = _load_model()
    rec = vosk.KaldiRecognizer(model, SAMPLE_RATE)
    q = queue.Queue()

    def _callback(indata, frames, time_info, status):
        q.put(bytes(indata))

    start = time.time()
    last_speech = None
    pieces = []

    try:
        with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1,
                               dtype="int16", blocksize=8000,
                               callback=_callback):
            while True:
                elapsed = time.time() - start
                if elapsed > max_seconds:
                    break
                if last_speech is None and elapsed > initial_wait:
                    break  # never spoke
                if last_speech is not None and \
                   (time.time() - last_speech) > silence_after:
                    break  # spoke, then went silent

                try:
                    data = q.get(timeout=0.2)
                except queue.Empty:
                    continue

                if rec.AcceptWaveform(data):
                    r = json.loads(rec.Result())
                    text = (r.get("text") or "").strip()
                    if text:
                        pieces.append(text)
                        last_speech = time.time()
                else:
                    # Partial result: use its presence as a "speech is
                    # happening" signal so we don't time-out mid-sentence.
                    pr = json.loads(rec.PartialResult())
                    if pr.get("partial"):
                        last_speech = time.time()
    except Exception as e:
        print(f"[audio] Recording error: {e}")
        return None

    final = json.loads(rec.FinalResult())
    tail = (final.get("text") or "").strip()
    if tail:
        pieces.append(tail)

    text = " ".join(p for p in pieces if p).strip().lower()
    return text or None


if __name__ == "__main__":
    print(f"Vosk available: {is_available()}")
    if not is_available():
        _diagnose_unavailable()
        raise SystemExit(1)
    print("Say something (up to 8 seconds)...")
    text = listen_once()
    print(f"Heard: {text!r}")
