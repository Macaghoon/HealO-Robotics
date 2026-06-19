#!/usr/bin/env python3
"""
stt_node.py
Heal-O speech-to-text via Vosk.

Two roles in one node:
  1. Wake-word listener. Continuously streams from the default mic
     through Vosk, looking for "Heal-O" (and tolerated mishearings).
     Publishes a single std_msgs/Empty on /heal_o/wake each time the
     wake word fires.
  2. Command capture. After a wake, captures one utterance with
     listen_once() and publishes the transcribed text as
     std_msgs/String on /heal_o/transcript.

Why one node, two topics: the Vosk model is large (~1.8 GB) and slow
to load; we want exactly one instance in memory. Splitting wake and
command across nodes would duplicate the load and the mic claim.

ROS API:
  Publishers:
    /heal_o/wake          (std_msgs/Empty)
    /heal_o/transcript    (std_msgs/String)

  Parameters:
    ~command_max_seconds  float (default 6.0) -- listen window after wake
    ~enabled              bool  (default True) -- master kill-switch

Example:
  $ rosrun heal_o_ros stt_node.py
  $ rostopic echo /heal_o/transcript
  # say "Heal-O ... what is a burn"
  # -> data: "what is a burn"
"""

import json
import os
import queue
import sys
import threading
import time

import rospy
from std_msgs.msg import Bool, Empty, String

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import numpy as np
    import sounddevice as sd
    import vosk
    AUDIO_DEPS_OK = True
except Exception as e:
    AUDIO_DEPS_OK = False
    AUDIO_DEPS_ERROR = str(e)

# Use the Heal-O Python package for model loading + command capture.
try:
    from heal_o import audio as heal_o_audio
    from heal_o.robot import WAKE_WORDS, _contains_wake
except Exception as e:
    heal_o_audio = None
    HEAL_O_IMPORT_ERROR = str(e)
else:
    HEAL_O_IMPORT_ERROR = ""


NODE_NAME = "stt_node"
WAKE_TOPIC = "/heal_o/wake"
TRANSCRIPT_TOPIC = "/heal_o/transcript"
# Latched topic published by tts_node: True while the robot is
# speaking. When True, the wake-listener drops audio + resets the
# recogniser so it doesn't transcribe the robot's own voice.
MIC_BUSY_TOPIC = "mic_busy"
# Service name (relative; resolves under /heal_o when launched in
# the heal_o group) for speaking the "Yes?" cue.
SPEAK_SERVICE = "speak_text"


class STTNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)

        if not AUDIO_DEPS_OK:
            raise RuntimeError(
                "audio deps missing: " + AUDIO_DEPS_ERROR
            )
        if heal_o_audio is None:
            raise RuntimeError(
                "heal_o.audio import failed: " + HEAL_O_IMPORT_ERROR
            )

        self.command_max_seconds = float(
            self._param("command_max_seconds", 6.0)
        )
        self.enabled = bool(self._param("enabled", True))

        self.wake_pub = rospy.Publisher(WAKE_TOPIC, Empty, queue_size=2)
        self.transcript_pub = rospy.Publisher(
            TRANSCRIPT_TOPIC, String, queue_size=2,
        )

        # Pause the wake listener while tts_node is speaking.
        self.mic_busy = False
        rospy.Subscriber(
            MIC_BUSY_TOPIC, Bool, self._on_mic_busy, queue_size=1,
        )

        # Coordination so the capture_speech service can briefly take
        # the mic from the wake loop. Setting `_wake_should_pause`
        # makes the wake loop exit (releasing the RawInputStream); the
        # capture handler waits on `_wake_actually_paused` before
        # opening its own stream via heal_o.audio.listen_once.
        self._wake_should_pause = threading.Event()
        self._wake_actually_paused = threading.Event()
        self._capture_lock = threading.Lock()

        # Service: capture one utterance without requiring the wake
        # word. Used by dialog_node for read-back confirmations and
        # medicine acknowledgement.
        from heal_o_ros.srv import CaptureSpeech
        self._capture_srv_type = CaptureSpeech
        rospy.Service(
            "capture_speech", CaptureSpeech, self._handle_capture,
        )

        # Try to grab the speak_text service so we can prompt "Yes?"
        # after a wake fires. Optional -- if tts isn't up we just
        # skip the cue.
        try:
            rospy.wait_for_service(SPEAK_SERVICE, timeout=5.0)
            from heal_o_ros.srv import Speak
            self.speak_proxy = rospy.ServiceProxy(SPEAK_SERVICE, Speak)
            rospy.loginfo("%s: speak_text service available for 'Yes?' cue",
                          NODE_NAME)
        except (rospy.ROSException, ImportError) as e:
            rospy.logwarn(
                "%s: speak_text not reachable (%s); skipping 'Yes?' cue",
                NODE_NAME, e,
            )
            self.speak_proxy = None

        rospy.loginfo(
            "%s loading Vosk from %s", NODE_NAME, heal_o_audio.MODEL_PATH,
        )
        self.model = heal_o_audio._load_model()
        rospy.loginfo("%s Vosk loaded", NODE_NAME)
        rospy.loginfo(
            "%s publishing %s + %s; max command listen %.1fs",
            NODE_NAME, WAKE_TOPIC, TRANSCRIPT_TOPIC,
            self.command_max_seconds,
        )

    def _on_mic_busy(self, msg):
        was = self.mic_busy
        self.mic_busy = bool(msg.data)
        if self.mic_busy != was:
            rospy.loginfo("[stt] mic_busy = %s", self.mic_busy)

    def _handle_capture(self, request):
        """capture_speech service handler.

        Briefly stops the wake-listener (which lets go of the mic),
        opens its own audio stream via heal_o.audio.listen_once, then
        resumes the wake loop. This is the multi-turn-dialog primitive
        used by dialog_node for schedule read-back and medicine ack.
        """
        resp = self._capture_srv_type._response_class()
        # Serialise concurrent capture requests so two dialogs don't
        # race for the mic.
        with self._capture_lock:
            self._wake_should_pause.set()
            try:
                # Wait for the wake loop to acknowledge the pause
                # (otherwise its open RawInputStream blocks ours).
                if not self._wake_actually_paused.wait(timeout=3.0):
                    rospy.logwarn(
                        "[stt] wake loop didn't pause in time; "
                        "capture may still fail"
                    )
                max_s = (request.max_seconds
                         if request.max_seconds and request.max_seconds > 0.0
                         else 6.0)
                rospy.loginfo("[stt] capture: listening up to %.1fs ...", max_s)
                try:
                    text = heal_o_audio.listen_once(max_seconds=max_s)
                except Exception as e:
                    rospy.logwarn("[stt] capture listen_once failed: %s", e)
                    text = None
            finally:
                self._wake_should_pause.clear()
                self._wake_actually_paused.clear()

        resp.success = bool(text)
        resp.text = text or ""
        resp.message = "ok" if text else "no speech captured"
        rospy.loginfo("[stt] capture result: %r", resp.text)
        return resp

    def _param(self, key, default):
        return rospy.get_param("~{0}".format(key), default)

    def _listen_for_wake(self, timeout=60.0):
        """Block until a wake word is heard or the timeout fires.
        Returns True on wake, False on timeout / shutdown.

        Debug logging: prints every NEW partial transcription Vosk
        produces and every final phrase. Lets you see exactly what
        the recognizer hears, which is essential when the wake word
        doesn't match (e.g. background noise, mishearings, mic issues).
        """
        rec = vosk.KaldiRecognizer(self.model, heal_o_audio.SAMPLE_RATE)
        q_audio = queue.Queue()
        last_partial = ""
        last_audio_log = 0.0

        def _cb(indata, frames, time_info, status):
            if status:
                rospy.logwarn_throttle(
                    5.0, "[stt] mic status: %s", status,
                )
            q_audio.put(bytes(indata))

        start = time.time()
        try:
            with sd.RawInputStream(
                samplerate=heal_o_audio.SAMPLE_RATE,
                channels=1, dtype="int16", blocksize=8000,
                callback=_cb,
            ):
                rospy.loginfo(
                    "[stt] mic open @ %dHz, listening...",
                    heal_o_audio.SAMPLE_RATE,
                )
                while not rospy.is_shutdown() \
                        and time.time() - start < timeout:
                    # External capture (dialog read-back, med ack) wants
                    # the mic; bail out so our RawInputStream releases.
                    if self._wake_should_pause.is_set():
                        return False

                    try:
                        data = q_audio.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    # Pause while tts_node is speaking so Vosk doesn't
                    # transcribe the robot's own voice (acoustic feedback).
                    # Drain the queue and reset the recogniser on resume
                    # so partial state from the robot's voice doesn't
                    # bleed into the user's next utterance.
                    if self.mic_busy:
                        while not q_audio.empty():
                            try:
                                q_audio.get_nowait()
                            except queue.Empty:
                                break
                        rec = vosk.KaldiRecognizer(
                            self.model, heal_o_audio.SAMPLE_RATE,
                        )
                        last_partial = ""
                        last_audio_log = time.time()
                        rospy.sleep(0.1)
                        continue

                    # Heartbeat every 10s so you know the loop is alive
                    # (and not blocked on the mic) even when Vosk is silent.
                    now = time.time()
                    if now - last_audio_log > 10.0:
                        rospy.loginfo(
                            "[stt] still listening (queue=%d) ...",
                            q_audio.qsize(),
                        )
                        last_audio_log = now

                    if rec.AcceptWaveform(data):
                        text = json.loads(rec.Result()).get("text", "")
                        if text:
                            rospy.loginfo("[stt] FINAL: %r", text)
                        if _contains_wake(text):
                            rospy.loginfo("[wake] match: %r", text)
                            return True
                        last_partial = ""
                    else:
                        partial = json.loads(
                            rec.PartialResult()
                        ).get("partial", "")
                        if partial and partial != last_partial:
                            rospy.loginfo("[stt] partial: %r", partial)
                            last_partial = partial
                        if _contains_wake(partial):
                            rospy.loginfo("[wake] partial match: %r", partial)
                            return True
            return False
        except Exception as e:
            rospy.logwarn("wake-listener error: %s", e)
            return False

    def spin(self):
        while not rospy.is_shutdown():
            # If a capture is requested, yield the mic to the service
            # handler and wait until it's done.
            if self._wake_should_pause.is_set():
                self._wake_actually_paused.set()
                rospy.loginfo("[stt] wake paused for capture")
                while (self._wake_should_pause.is_set()
                        and not rospy.is_shutdown()):
                    rospy.sleep(0.1)
                rospy.loginfo("[stt] wake resumed")
                continue

            if not self.enabled:
                rospy.sleep(0.5)
                continue
            rospy.loginfo("[STANDBY] listening for wake word...")
            if not self._listen_for_wake(timeout=60.0):
                continue

            self.wake_pub.publish(Empty())

            # Cue the user that we're listening. The mic_busy flag from
            # tts_node ensures the wake loop doesn't transcribe this
            # speech, AND listen_once below won't start capturing the
            # user's reply until "Yes?" finishes playing (the service
            # call blocks).
            if self.speak_proxy is not None:
                try:
                    self.speak_proxy(text="Yes?")
                except rospy.ServiceException as e:
                    rospy.logwarn("speak 'Yes?' failed: %s", e)

            rospy.loginfo(
                "[LISTENING] command up to %.1fs...",
                self.command_max_seconds,
            )
            text = heal_o_audio.listen_once(
                max_seconds=self.command_max_seconds
            )
            if not text:
                rospy.loginfo("[stt] no command heard")
                continue

            rospy.loginfo("[COMMAND] %r", text)
            self.transcript_pub.publish(String(data=text))


def main():
    STTNode().spin()


if __name__ == "__main__":
    main()
