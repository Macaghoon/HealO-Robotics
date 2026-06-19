#!/usr/bin/env python3
"""
tts_node.py
Heal-O text-to-speech service.

Speaks `text` through the highest-quality TTS available, in this order:
  1. Piper neural CLI from the conda heal_o env (warm female voice).
     Reused at runtime so we don't have to install ~100 MB of Piper
     deps into system Python -- the conda env already has them.
  2. heal_o.speech.speak() -- the in-package 4-layer fallback
     (Piper-Python -> pyttsx3 -> espeak-ng -> print). Used when the
     conda Piper isn't reachable.

Why a service (not a topic): TTS is request/response. The caller
needs to know when the audio is done before doing the next thing
(e.g. dialog_node speaks "Yes?" and then expects to start listening).
A topic would not give that completion signal.

ROS API:
  Services:
    speak_text            (heal_o_ros/Speak)
    Resolves under the launch group to: /heal_o/speak_text

Example:
  $ roslaunch heal_o_ros foundation.launch        # (or dialog_only)
  $ rosservice call /heal_o/speak_text "text: 'hello from heal-o'"
  # success: true
  # When running the node standalone (not via launch), the service
  # is at /speak_text (no /heal_o prefix).

Parameters:
  ~piper_cli            absolute path to a Piper executable
                        (default: ~/miniforge3/envs/heal_o/bin/piper)
  ~piper_voice_onnx     absolute path to the .onnx voice model
                        (default: Robotic_models/piper/en_US-lessac-medium.onnx)
  ~piper_sample_rate    int, Piper output rate (default 22050)
"""

import os
import shutil
import subprocess
import sys
import threading

import rospy
from std_msgs.msg import Bool

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from heal_o.speech import speak as heal_o_speak
from heal_o_ros.srv import Speak, SpeakResponse


NODE_NAME = "tts_node"
SERVICE = "speak_text"
# Latched bool: published true while the robot is speaking, false
# when audio playback finishes. stt_node subscribes so the wake
# listener doesn't transcribe the robot's own voice as a command.
MIC_BUSY_TOPIC = "mic_busy"

# Defaults assume the conda heal_o env has Piper installed (it does
# on the dev rig; both the Python package and the CLI binary live at
# the standard miniforge location).
_DEFAULT_PIPER_CLI = os.path.expanduser(
    "~/miniforge3/envs/heal_o/bin/piper"
)
_DEFAULT_VOICE_ONNX = os.path.join(
    _REPO_ROOT, "Robotic_models", "piper", "en_US-lessac-medium.onnx",
)


class TTSNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)
        # Single lock so two concurrent callers can't garble audio,
        # mirroring SPEAK_LOCK in heal_o.robot.
        self.lock = threading.Lock()

        self.piper_cli = self._param("piper_cli", _DEFAULT_PIPER_CLI)
        self.piper_voice = self._param("piper_voice_onnx", _DEFAULT_VOICE_ONNX)
        self.piper_rate = int(self._param("piper_sample_rate", 22050))
        self.aplay = shutil.which("aplay")

        # Pre-flight check: does the Piper CLI path work?
        self.piper_ok = (
            os.path.isfile(self.piper_cli)
            and os.access(self.piper_cli, os.X_OK)
            and os.path.isfile(self.piper_voice)
            and self.aplay is not None
        )
        if self.piper_ok:
            rospy.loginfo(
                "%s: Piper CLI ready (cli=%s, voice=%s)",
                NODE_NAME, self.piper_cli,
                os.path.basename(self.piper_voice),
            )
        else:
            rospy.logwarn(
                "%s: Piper CLI unavailable -- "
                "cli_exists=%s, voice_exists=%s, aplay=%s. "
                "Falling back to heal_o.speech (pyttsx3 / espeak).",
                NODE_NAME,
                os.path.isfile(self.piper_cli),
                os.path.isfile(self.piper_voice),
                self.aplay,
            )

        # Latched so stt_node (or any late subscriber) gets the
        # current speaking state without having to wait for the next
        # transition.
        self.mic_busy_pub = rospy.Publisher(
            MIC_BUSY_TOPIC, Bool, queue_size=1, latch=True,
        )
        # Start in "not busy" so stt_node knows the mic is free.
        self.mic_busy_pub.publish(Bool(data=False))

        rospy.Service(SERVICE, Speak, self._handle_speak)
        rospy.loginfo("%s ready: %s", NODE_NAME, SERVICE)

    def _param(self, key, default):
        return rospy.get_param("~{0}".format(key), default)

    def _speak_via_piper_cli(self, text):
        """Run text through `piper --output-raw | aplay`. Blocks until
        the audio finishes playing. Raises on failure so the caller can
        fall back to the Python TTS chain."""
        piper = subprocess.Popen(
            [
                self.piper_cli,
                "-m", self.piper_voice,
                "--output-raw",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        aplay = subprocess.Popen(
            [
                self.aplay,
                "-r", str(self.piper_rate),
                "-f", "S16_LE",
                "-c", "1",
                "-q",
            ],
            stdin=piper.stdout,
            stderr=subprocess.PIPE,
        )
        # Allow piper to receive SIGPIPE if aplay exits early
        piper.stdout.close()

        piper.stdin.write(text.encode("utf-8"))
        piper.stdin.close()

        piper_rc = piper.wait()
        aplay_rc = aplay.wait()

        if piper_rc != 0 or aplay_rc != 0:
            err_pi = piper.stderr.read().decode("utf-8", errors="replace")[:200]
            err_ap = aplay.stderr.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(
                "piper exit={0} aplay exit={1} | piper_err={2!r} aplay_err={3!r}"
                .format(piper_rc, aplay_rc, err_pi, err_ap)
            )

    def _handle_speak(self, request):
        text = (request.text or "").strip()
        resp = SpeakResponse()
        if not text:
            resp.success = False
            resp.message = "empty text"
            return resp

        rospy.loginfo("[tts] speaking: %r", text[:80])

        try:
            with self.lock:
                # Tell stt_node we're about to play audio so it can
                # pause the wake listener (otherwise the recogniser
                # would transcribe the robot's own voice).
                self.mic_busy_pub.publish(Bool(data=True))
                try:
                    if self.piper_ok:
                        try:
                            self._speak_via_piper_cli(text)
                            resp.success = True
                            resp.message = "spoken (piper-cli)"
                            return resp
                        except Exception as e:
                            rospy.logwarn(
                                "Piper CLI failed (%s); falling back", e,
                            )
                            # Mark Piper as broken for this session so
                            # we don't keep retrying on every speak.
                            self.piper_ok = False
                    # Fallback chain: heal_o.speech.speak() handles
                    # its own Piper-Python / pyttsx3 / espeak / print.
                    heal_o_speak(text)
                    resp.success = True
                    resp.message = "spoken (fallback)"
                finally:
                    # Always release the mic, even on failure, so
                    # stt_node can resume listening.
                    self.mic_busy_pub.publish(Bool(data=False))
        except Exception as e:
            resp.success = False
            resp.message = "speak failed: {0}".format(e)
            rospy.logwarn("speak failed: %s", e)
        return resp


def main():
    TTSNode()
    rospy.spin()


if __name__ == "__main__":
    main()
