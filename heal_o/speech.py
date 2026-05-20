"""
speech.py
Heal-O text-to-speech module. (Linux build.)

Everything in the project (greeting, reminders, LLM, burn result, robot
dialog) calls speak(). To stay demo-safe (section 9 Backup Plan), this
module tries FOUR layers in order:

  1. Piper neural TTS   (warm, natural voice; needs onnx voice file)
  2. pyttsx3            (decent if it initialises cleanly)
  3. espeak-ng command  (system command, robotic but always works on Linux)
  4. text only          (always works, never crashes the demo)

Even on a fresh Linux machine with nothing installed, Heal-O still
"responds" by printing text, and you explain the speaker honestly.
"""

import os
import shutil
import subprocess

# --- Layer 1: Piper neural TTS (offline, neural, warm) ---
# Lives at Robotic_models/piper/<voice>.onnx + .onnx.json
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PIPER_DIR = os.path.join(_PROJECT_ROOT, "Robotic_models", "piper")
PIPER_VOICE = os.environ.get("HEAL_O_PIPER_VOICE", "en_US-lessac-medium")
_PIPER_MODEL_PATH = os.path.join(_PIPER_DIR, f"{PIPER_VOICE}.onnx")

try:
    from piper import PiperVoice
    import sounddevice as sd
    import numpy as np
    _PIPER_AVAILABLE = os.path.isfile(_PIPER_MODEL_PATH)
except Exception:
    _PIPER_AVAILABLE = False

# --- Layer 2: pyttsx3 ---
try:
    import pyttsx3
    _PYTTSX3_AVAILABLE = True
except Exception:
    _PYTTSX3_AVAILABLE = False

# --- Layer 3: system espeak-ng / espeak command ---
_ESPEAK_CMD = shutil.which("espeak-ng") or shutil.which("espeak")


class Voice:
    def __init__(self, rate=170, volume=1.0):
        """
        rate   = words per minute (170 is calm and clear for a demo)
        volume = 0.0 to 1.0  (only used by pyttsx3 layer)
        """
        self.rate = rate
        self.engine = None
        self.piper_voice = None
        self.mode = "text"  # becomes "piper" / "pyttsx3" / "espeak" if available

        # Try layer 1: Piper neural TTS
        if _PIPER_AVAILABLE:
            try:
                self.piper_voice = PiperVoice.load(_PIPER_MODEL_PATH)
                self.mode = "piper"
                print(f"[speech] Piper voice loaded: {PIPER_VOICE}")
                return
            except Exception as e:
                print(f"[speech] Piper init failed: {e}")
                self.piper_voice = None

        # Try layer 2: pyttsx3
        if _PYTTSX3_AVAILABLE:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty("rate", rate)
                self.engine.setProperty("volume", volume)
                self.mode = "pyttsx3"
                return
            except Exception as e:
                print(f"[speech] pyttsx3 init failed: {e}")
                self.engine = None

        # Try layer 3: espeak shell
        if _ESPEAK_CMD:
            self.mode = "espeak"
            return

        # Layer 4: text only
        print("[speech] No TTS engine found. Running in text-only mode.")
        print("[speech] To enable a warm voice: pip install piper-tts and "
              "place a .onnx voice in Robotic_models/piper/")
        print("[speech] Or for basic audio:  sudo apt install espeak-ng")

    def _speak_piper(self, text):
        """Stream Piper synthesis to the speakers. Returns True on success.

        Piper's API: voice.synthesize(text) yields AudioChunk objects, each
        with an `audio_int16_array` (already int16 numpy) and a `sample_rate`.
        We stream chunk by chunk so audio starts playing while later
        sentences are still being synthesized.
        """
        try:
            sample_rate = self.piper_voice.config.sample_rate
            with sd.OutputStream(samplerate=sample_rate, channels=1,
                                 dtype="int16") as stream:
                for chunk in self.piper_voice.synthesize(text):
                    stream.write(chunk.audio_int16_array)
            return True
        except Exception as e:
            print(f"[speech] Piper playback failed: {e}")
            return False

    def speak(self, text):
        """
        Speak the text. ALWAYS prints it too, so the demo is safe even
        if audio fails mid-presentation (section 9 backup rule).
        """
        print(f"Heal-O: {text}")

        if self.mode == "piper":
            if self._speak_piper(text):
                return
            # Piper failed -- try the next layer
            if _PYTTSX3_AVAILABLE:
                self.mode = "pyttsx3"
                try:
                    self.engine = pyttsx3.init()
                    self.engine.setProperty("rate", self.rate)
                except Exception:
                    self.engine = None

        if self.mode == "pyttsx3":
            try:
                self.engine.say(text)
                self.engine.runAndWait()
                return
            except Exception as e:
                print(f"[speech] pyttsx3 playback failed: {e}")

        if self.mode == "espeak" or _ESPEAK_CMD:
            try:
                subprocess.run(
                    [_ESPEAK_CMD, "-s", str(self.rate), text],
                    check=True,
                )
                return
            except Exception as e:
                print(f"[speech] espeak playback failed: {e}")

        # If we reach here, only text was shown. That is acceptable
        # and intentional per the Backup Plan.


# A single shared voice the rest of the project imports.
voice = Voice()


def speak(text):
    """Convenience function: from heal_o.speech import speak"""
    voice.speak(text)


if __name__ == "__main__":
    print("=== Heal-O TTS test ===")
    print(f"Active mode: {voice.mode}")
    print(f"Piper available: {_PIPER_AVAILABLE}  ({_PIPER_MODEL_PATH})")
    print()
    speak("Hi, I am Heal-O. I am here to help you take care of your health today.")
    speak("It is time to drink some water. A small glass now would be good for your health.")
    speak("This image is classified as a possible second-degree burn. "
          "Please consult a healthcare professional for confirmation.")
    print("\n=== Test complete ===")
    if voice.mode == "text":
        print("Text-only right now. For a warm voice: pip install piper-tts "
              "and place a voice file in Robotic_models/piper/")
