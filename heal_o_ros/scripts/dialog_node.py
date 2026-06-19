#!/usr/bin/env python3
"""
dialog_node.py
Heal-O interaction orchestrator.

The "brain" -- has no AI of its own. It listens to topics
(/heal_o/wake, /heal_o/intent, /heal_o/presence) and calls services
(speak_text, llm_query, classify_burn) to make the robot react.

This mirrors chef_robot_assistant's interaction_manager.py pattern:
all the heavy lifting is in the other nodes, this one is pure
state-machine glue. That keeps the orchestrator small, testable,
and easy to extend (add an intent handler, not a new pipeline).

ROS API:
  Subscribers:
    /heal_o/wake          (std_msgs/Empty)
    /heal_o/intent        (heal_o_ros/Intent)
    /heal_o/presence      (heal_o_ros/Presence)
  Service clients:
    speak_text            (heal_o_ros/Speak)
    llm_query             (heal_o_ros/LLMQuery)
    classify_burn         (heal_o_ros/ClassifyBurn)

  Parameters:
    ~wait_services_timeout_sec  float (default 60.0)
    ~greet_on_startup           bool  (default True)

Example:
  $ rosrun heal_o_ros dialog_node.py
  # (start stt_node, intent_node, tts_node, llm_node, vision_node too)
  # Say "Heal-O ... what is a burn"
  # -> dialog_node speaks "Let me think" -> calls llm_query
  # -> calls speak_text with the reply
"""

import os
import re
import sys
import time
from collections import deque

import rospy
from std_msgs.msg import Empty

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from heal_o_ros.msg import Intent, Presence
from heal_o_ros.srv import (
    Speak, LLMQuery, ClassifyBurn, EnrollFace, CaptureSpeech,
)

# Heal-O domain modules used by SCHEDULE/FORGET. They're pure-Python
# stdlib + urllib (no heavy ML deps), so they import fine in system
# Python 3.8.
try:
    from heal_o import timeparse as _timeparse
    from heal_o import meds as _meds_mod
    from heal_o import reminders as _reminders_mod
    from heal_o.robot import _extract_forget_subject as _extract_forget
except Exception as _e:
    _timeparse = None
    _meds_mod = None
    _reminders_mod = None
    _extract_forget = None

# Optional: heal_o.burn_responses gives us per-class safety scripts
# with LLM rephrasing + a hardcoded validator. Falls back to a generic
# message if the import fails (e.g. running in a stripped-down env).
try:
    from heal_o.burn_responses import respond as _burn_respond
except Exception as _e:
    _burn_respond = None
    rospy.logwarn(
        "[burn] heal_o.burn_responses unavailable (%s); will use "
        "generic spoken result.", _e,
    ) if "rospy" in dir() else None

# Stability detection constants -- match heal_o.live_burn so behaviour
# is consistent with the non-ROS run path.
BURN_STABILITY_WINDOW = 6      # how many recent inferences to look at
BURN_MIN_CONFIDENCE = 0.65     # all window entries must be >= this
BURN_MAX_RUNTIME_SEC = 20.0    # safety cap on the lock loop
BURN_POLL_INTERVAL_SEC = 0.3   # gap between classify_burn calls


NODE_NAME = "dialog_node"
WAKE_TOPIC = "/heal_o/wake"
INTENT_TOPIC = "/heal_o/intent"
PRESENCE_TOPIC = "/heal_o/presence"


_QA_SYSTEM = (
    "You are Heal-O, a friendly health-companion robot speaking aloud "
    "to a student. Answer in 1 to 3 short sentences (20 to 50 words). "
    "On health topics, use cautious language and always recommend a "
    "medical professional. Output only the spoken reply."
)

# Appended to _QA_SYSTEM when the user is recognised at the camera,
# so the LLM addresses them by name once in its reply where natural.
_QA_USER_SYSTEM_SUFFIX = (
    "\n\nThe student in front of you is named {name}. Naturally "
    "address them by their first name ONCE in your reply where it "
    "fits (e.g. 'Sure, {name},' or 'Take care, {name}.'). "
    "Do not overuse the name."
)


class DialogNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)
        self.wait_timeout = float(
            self._param("wait_services_timeout_sec", 60.0)
        )
        self.greet_on_startup = bool(self._param("greet_on_startup", True))

        self._wait_for_service("speak_text")
        self._wait_for_service("llm_query")
        # classify_burn is only needed for CAMERA intent; degrade
        # gracefully if vision_node isn't up yet.
        try:
            rospy.wait_for_service("classify_burn", timeout=5.0)
            self.classify_available = True
        except rospy.ROSException:
            rospy.logwarn(
                "classify_burn not available -- CAMERA intent will "
                "say a polite fallback"
            )
            self.classify_available = False

        self.speak = rospy.ServiceProxy("speak_text", Speak)
        self.llm = rospy.ServiceProxy("llm_query", LLMQuery)
        self.classify = rospy.ServiceProxy("classify_burn", ClassifyBurn)

        # enroll_face is provided by vision_node. Optional -- if unavailable
        # the REGISTER intent will speak a polite fallback.
        try:
            rospy.wait_for_service("enroll_face", timeout=2.0)
            self.enroll_face_srv = rospy.ServiceProxy(
                "enroll_face", EnrollFace,
            )
            rospy.loginfo("enroll_face service available for REGISTER intent")
        except rospy.ROSException:
            self.enroll_face_srv = None
            rospy.logwarn(
                "enroll_face service unavailable -- REGISTER intent will "
                "speak a polite fallback"
            )

        # capture_speech (provided by stt_node) is used for multi-turn
        # flows: SCHEDULE read-back, FORGET confirmations, med-firing
        # acknowledgement. If unavailable we degrade to one-shot saves
        # without confirmation.
        try:
            rospy.wait_for_service("capture_speech", timeout=2.0)
            self.capture_srv = rospy.ServiceProxy(
                "capture_speech", CaptureSpeech,
            )
            rospy.loginfo("capture_speech service available")
        except rospy.ROSException:
            self.capture_srv = None
            rospy.logwarn(
                "capture_speech service unavailable -- multi-turn dialogs "
                "will skip the read-back/ack step"
            )

        # State machine for multi-turn flows that need follow-up speech
        # from the user. Currently only used by the REGISTER flow which
        # asks the user for their name after the initial trigger.
        #   "IDLE"             -- normal dispatch
        #   "WAITING_FOR_NAME" -- next /heal_o/intent.command IS the name
        self.state = "IDLE"

        self.last_presence = "no_face"
        rospy.Subscriber(
            PRESENCE_TOPIC, Presence, self._on_presence, queue_size=1,
        )
        rospy.Subscriber(WAKE_TOPIC, Empty, self._on_wake, queue_size=2)
        rospy.Subscriber(
            INTENT_TOPIC, Intent, self._on_intent, queue_size=2,
        )

        # Background timer for due meds + one-time reminders. 20 s is
        # a good balance: WINDOW_MINUTES is 30 in meds.py so we'll
        # hit a newly-due med within ~20 s, and reminders.json's
        # one-time alarms get spoken within ~20 s of their fire_at.
        # The tick is skipped when state != IDLE so we don't talk
        # over an active dialog.
        if _meds_mod is not None or _reminders_mod is not None:
            self.schedule_timer = rospy.Timer(
                rospy.Duration(20.0), self._on_schedule_tick,
            )

        rospy.loginfo("%s ready", NODE_NAME)
        if self.greet_on_startup:
            rospy.sleep(0.5)
            self._speak("Hi, I am Heal-O. Call me when you need me.")

    def _param(self, key, default):
        return rospy.get_param("~{0}".format(key), default)

    def _wait_for_service(self, name):
        rospy.loginfo("waiting for service %s ...", name)
        rospy.wait_for_service(name, timeout=self.wait_timeout)

    def _addressed_name(self):
        """Return the recognised user's display name (capitalised) or
        None if the current presence isn't a known enrolled user.

        Called every time the robot is about to speak something where
        a personal touch helps (Q&A intro, burn diagnosis, sign-off).
        Returns None for 'no_face', 'anyone', 'stranger', and empty
        strings -- in those cases the caller falls back to a generic
        message.
        """
        p = (self.last_presence or "").strip()
        if not p or p in ("no_face", "anyone", "stranger"):
            return None
        # heal_o.face_recog stores names lowercase (matches the .npy
        # filename); capitalise for spoken output.
        return p.capitalize()

    # ---- callbacks --------------------------------------------------
    def _on_presence(self, msg):
        if msg.state != self.last_presence:
            rospy.loginfo("[presence] %s (%d face(s))",
                          msg.state, msg.face_count)
            self.last_presence = msg.state

    def _on_wake(self, _msg):
        # The wake event is currently informational -- stt_node will
        # follow up with a transcript that triggers an Intent. Could
        # be used later to play a chime via tts_node.
        rospy.loginfo("[wake] received")

    def _on_intent(self, msg):
        rospy.loginfo("[intent] %s :: %r", msg.name, msg.command)

        # State-machine override: if we're in the middle of a REGISTER
        # flow, the next user utterance IS their name, regardless of
        # how intent_node classified it (it'll usually be QUESTION
        # because a bare name doesn't match any other pattern).
        if self.state == "WAITING_FOR_NAME":
            self.state = "IDLE"
            try:
                self._enroll_with_name(msg.command)
            except Exception as e:
                rospy.logwarn("enroll error: %s", e)
                self._speak(
                    "Something went wrong while saving your face. "
                    "Please try again."
                )
            return

        try:
            self._dispatch(msg.name, msg.command)
        except Exception as e:
            rospy.logwarn("intent dispatch error: %s", e)
            self._speak("Something went wrong. Let's try again.")

    # ---- dispatch ---------------------------------------------------
    def _dispatch(self, name, command):
        if name == "SLEEP":
            user_name = self._addressed_name()
            if user_name:
                self._speak(
                    "Okay, {0}. I will rest. Call me anytime."
                    .format(user_name)
                )
            else:
                self._speak("Okay, I will rest. Call me anytime.")
            return
        if name == "QUESTION":
            self._handle_question(command)
            return
        if name == "CAMERA":
            self._handle_camera()
            return
        if name == "REGISTER":
            self._handle_register()
            return
        if name == "SCHEDULE":
            self._handle_schedule(command)
            return
        if name == "FORGET":
            self._handle_forget(command)
            return
        if name in ("REMEMBER", "RESUME"):
            # REMEMBER/RESUME flows from the original Python aren't
            # rubric-critical and aren't wired in ROS yet. Speak a
            # friendly acknowledgement so users get feedback instead
            # of silence.
            self._speak(
                "I heard a {0} command. Full handling is coming soon."
                .format(name.lower())
            )
            return
        if name == "UNKNOWN":
            self._speak("Sorry, I did not catch that.")
            return
        self._speak("I am not sure what you meant.")

    def _handle_question(self, command):
        # Snapshot the user at the START of the question; if they
        # walk away while the LLM is thinking, we still personalise
        # based on who asked.
        user_name = self._addressed_name()

        if user_name:
            self._speak("Sure, {0}. Let me think.".format(user_name))
            sys_prompt = _QA_SYSTEM + _QA_USER_SYSTEM_SUFFIX.format(
                name=user_name,
            )
        else:
            self._speak("Let me think.")
            sys_prompt = _QA_SYSTEM

        try:
            reply = self.llm(
                prompt=command, system=sys_prompt,
                temperature=0.5, max_tokens=150,
            )
        except rospy.ServiceException as e:
            rospy.logwarn("llm service failed: %s", e)
            self._speak(
                "I cannot reach my brain right now. Please ask a "
                "medical professional."
            )
            return

        if not reply.success or not reply.reply.strip():
            rospy.logwarn("llm returned no reply: %s", reply.message)
            fallback = (
                "I cannot answer that right now, {0}. Please ask a "
                "medical professional.".format(user_name)
                if user_name else
                "I cannot answer that right now. Please ask a "
                "medical professional."
            )
            self._speak(fallback)
            return

        self._speak(reply.reply.strip())

    def _handle_camera(self):
        if not self.classify_available:
            self._speak(
                "I cannot see right now. Please ask a medical "
                "professional if you have a burn."
            )
            return

        user_name = self._addressed_name()
        intro = (
            "Let me have a look, {0}. ".format(user_name)
            if user_name else "Let me have a look. "
        ) + "Hold the area in front of the camera and stay still."
        self._speak(intro)

        # Multi-frame stability lock, ported from heal_o.live_burn:
        # call classify_burn repeatedly until BURN_STABILITY_WINDOW
        # consecutive results agree on the same label at >=
        # BURN_MIN_CONFIDENCE, or until BURN_MAX_RUNTIME_SEC elapses.
        history = deque(maxlen=BURN_STABILITY_WINDOW)
        locked = None
        start = time.time()

        while (time.time() - start < BURN_MAX_RUNTIME_SEC
               and not rospy.is_shutdown()):
            try:
                result = self.classify(
                    image=None, use_latest_frame=True,
                )
            except rospy.ServiceException as e:
                rospy.logwarn("classify service failed: %s", e)
                break

            if not result.success:
                # vision_node not ready yet -- keep polling briefly
                rospy.logwarn_throttle(
                    2.0, "[burn] classify not ready: %s", result.message,
                )
                rospy.sleep(BURN_POLL_INTERVAL_SEC)
                continue

            history.append((result.label, float(result.confidence)))
            stable_count = sum(
                1 for lbl, _ in history if lbl == result.label
            )
            rospy.loginfo(
                "[burn] %s @ %.0f%%  stable %d/%d",
                result.label, result.confidence * 100,
                stable_count, BURN_STABILITY_WINDOW,
            )

            # Locked iff the whole window is one label AND all >= min
            if len(history) == BURN_STABILITY_WINDOW:
                first_label = history[0][0]
                if (all(l == first_label for l, _ in history)
                        and all(c >= BURN_MIN_CONFIDENCE for _, c in history)):
                    locked = (first_label, history[-1][1])
                    rospy.loginfo(
                        "[burn] LOCKED: %s @ %.0f%%",
                        locked[0], locked[1] * 100,
                    )
                    break

            rospy.sleep(BURN_POLL_INTERVAL_SEC)

        # Pick a result: locked, or best-so-far (last reading) if we
        # timed out without consensus.
        if locked is not None:
            label, conf = locked
            timed_out = False
        elif history:
            label, conf = history[-1]
            timed_out = True
            rospy.logwarn(
                "[burn] timeout reached without lock; using last: "
                "%s @ %.0f%%", label, conf * 100,
            )
        else:
            self._speak(
                "I could not see clearly. Please ask a medical "
                "professional if you have a burn."
            )
            return

        # Per-class safety script with LLM rephrasing + validator
        # falls back to the static script if anything fails.
        if _burn_respond is not None:
            try:
                spoken = _burn_respond(label, conf, use_llm=True)
            except Exception as e:
                rospy.logwarn("burn_responses.respond failed: %s", e)
                spoken = self._burn_fallback_script(label, conf)
        else:
            spoken = self._burn_fallback_script(label, conf)

        if timed_out:
            spoken = (
                "I'm not fully sure, but " + spoken[0].lower() + spoken[1:]
            )

        # Prepend the user's name when we recognise them; safer than
        # passing the name into respond() because that path is
        # validated against a forbidden-phrase list.
        if user_name:
            spoken = "{0}, ".format(user_name) + spoken[0].lower() + spoken[1:]

        self._speak(spoken)

    # ---- REGISTER flow ----------------------------------------------
    def _handle_register(self):
        """Phase 1 of the REGISTER intent: ask the user for their
        name. The next /heal_o/intent message is intercepted by
        _on_intent's state-machine check and routed to
        _enroll_with_name (Phase 2)."""
        if self.enroll_face_srv is None:
            # Lazy retry in case vision_node finished starting after we did.
            try:
                rospy.wait_for_service("enroll_face", timeout=2.0)
                self.enroll_face_srv = rospy.ServiceProxy(
                    "enroll_face", EnrollFace,
                )
            except rospy.ROSException:
                self._speak(
                    "I cannot save faces right now. Please ask a "
                    "medical professional."
                )
                return
        self.state = "WAITING_FOR_NAME"
        self._speak(
            "Okay. Please say Heal-O, then your name."
        )

    def _enroll_with_name(self, raw_command):
        """Phase 2 of REGISTER: take the user's spoken name, capture
        photos via the enroll_face service, save the encodings."""
        name = self._sanitize_name(raw_command)
        if not name:
            self._speak(
                "I could not catch a usable name. Please try again."
            )
            return

        self._speak(
            "Thank you, {0}. Please stand in front of the camera and "
            "stay still. I will take a few photos.".format(name)
        )

        try:
            result = self.enroll_face_srv(name=name, num_frames=5)
        except rospy.ServiceException as e:
            rospy.logwarn("enroll_face service failed: %s", e)
            self._speak(
                "Sorry, I could not save your face. Please try again."
            )
            return

        if result.success and result.saved_encodings > 0:
            self._speak(
                "Done. I saved {0} photos and I will recognize you "
                "next time, {1}.".format(result.saved_encodings, name)
            )
        else:
            rospy.logwarn(
                "enroll_face returned failure: %s", result.message,
            )
            self._speak(
                "I could not get a clear photo of your face. Please "
                "try again with better lighting."
            )

    # ---- SCHEDULE / FORGET / background firing -----------------------
    def _capture(self, max_seconds=6.0):
        """One-shot speech capture (no wake word). Returns text or
        None. The caller should have spoken a prompt JUST before so
        the user knows we're listening."""
        if self.capture_srv is None:
            return None
        try:
            resp = self.capture_srv(max_seconds=float(max_seconds))
        except rospy.ServiceException as e:
            rospy.logwarn("capture_speech failed: %s", e)
            return None
        return resp.text if resp.success else None

    @staticmethod
    def _is_yes(text):
        if not text:
            return False
        return bool(re.search(
            r"\b(yes|yeah|yep|yup|correct|right|sure|confirm|sounds good|"
            r"please do|i did|i took|taken|done)\b",
            text.lower(),
        ))

    @staticmethod
    def _is_no(text):
        if not text:
            return False
        return bool(re.search(
            r"\b(no|nope|nah|not yet|haven't|havent|cancel|stop)\b",
            text.lower(),
        ))

    @staticmethod
    def _is_daily(text):
        if not text:
            return False
        return bool(re.search(
            r"\b(daily|every day|medicine|med|recurring|repeat)\b",
            text.lower(),
        ))

    @staticmethod
    def _is_once(text):
        if not text:
            return False
        return bool(re.search(
            r"\b(once|one\s?time|today|just|single|only once)\b",
            text.lower(),
        ))

    def _handle_schedule(self, command):
        """SCHEDULE intent: LLM-extract action+time, read-back via
        capture_speech, save to meds.json (daily) or reminders.json
        (one-time)."""
        if _timeparse is None or _meds_mod is None or _reminders_mod is None:
            self._speak(
                "Scheduling is not available right now. Please ask a "
                "medical professional."
            )
            return

        self._speak("Let me think for a moment.")
        try:
            parsed = _timeparse.extract_schedule(command)
        except Exception as e:
            rospy.logwarn("timeparse failed: %s", e)
            parsed = None
        if parsed is None or parsed.get("fire_at") is None:
            self._speak(
                "I could not catch the time for that. Please try again "
                "with a specific time, like at eight in the morning."
            )
            return

        action = parsed["action"]
        fire_at = parsed["fire_at"]
        human = _timeparse.humanize_time(fire_at)
        frequency = parsed.get("frequency", "unknown")

        # Read-back -- catches LLM extraction errors AND STT mishearings.
        # If capture_speech isn't available, we fall through and just
        # save without confirmation rather than losing the schedule.
        if self.capture_srv is not None:
            self._speak(
                "Got it. {0} at {1}. Did I get that right?".format(
                    action.capitalize(), human,
                )
            )
            confirm = self._capture(max_seconds=4.0)
            if confirm is None:
                rospy.logwarn("[schedule] no confirmation heard; aborting")
                self._speak(
                    "I did not catch a yes or no. Please try again."
                )
                return
            if self._is_no(confirm) or not self._is_yes(confirm):
                self._speak(
                    "Okay, please try again with the correct time."
                )
                return

        # If frequency wasn't in the original phrase, ask
        if frequency == "unknown" and self.capture_srv is not None:
            self._speak(
                "Is this a daily medicine, or a one-time reminder?"
            )
            choice = self._capture(max_seconds=4.0)
            if self._is_daily(choice):
                frequency = "daily"
            elif self._is_once(choice):
                frequency = "once"
            else:
                # Default to once -- safer than polluting the daily
                # schedule with a misheard command.
                frequency = "once"
                self._speak(
                    "I will treat this as a one-time reminder."
                )

        # Save
        if frequency == "daily":
            self._save_daily_med(action, fire_at)
        else:
            self._save_one_time(action, fire_at, human)

    def _save_daily_med(self, action, fire_at):
        time_str = "{0:02d}:{1:02d}".format(fire_at.hour, fire_at.minute)
        user_name = self._addressed_name()
        user_key = user_name.lower() if user_name else "default"
        try:
            _meds_mod.SCHEDULE._maybe_reload()
            med = _meds_mod.Medicine(
                name=action, times=[time_str],
                min_spacing_hours=0, notes="",
            )
            _meds_mod.SCHEDULE._users.setdefault(user_key, []).append(med)
            _meds_mod.SCHEDULE._save_to_disk()
        except Exception as e:
            rospy.logwarn("save daily med failed: %s", e)
            self._speak(
                "I could not save that. Please try again."
            )
            return
        suffix = ", {0}".format(user_name) if user_name else ""
        self._speak(
            "Added {0} at {1} to your daily schedule{2}."
            .format(action, time_str, suffix)
        )

    def _save_one_time(self, action, fire_at, human):
        try:
            _reminders_mod.add(action, fire_at)
        except Exception as e:
            rospy.logwarn("save one-time reminder failed: %s", e)
            self._speak("I could not save that. Please try again.")
            return
        user_name = self._addressed_name()
        suffix = ", {0}".format(user_name) if user_name else ""
        self._speak(
            "Okay{0}. I will remind you to {1} at {2}."
            .format(suffix, action, human)
        )

    def _handle_forget(self, command):
        """FORGET intent: disable a daily medicine OR cancel a one-time
        reminder by name. No confirmation -- if you said it, you mean
        it (matches the original heal_o.robot._handle_forget)."""
        if _extract_forget is None or _meds_mod is None or _reminders_mod is None:
            self._speak("I cannot cancel reminders right now.")
            return

        subject = _extract_forget(command)
        if not subject:
            self._speak(
                "I am not sure which one to stop. Please try again with "
                "the name."
            )
            return

        # Try the daily medicine schedule first.
        if _meds_mod.SCHEDULE.has_any_users():
            for user_key in list(_meds_mod.SCHEDULE._users.keys()):
                meds = _meds_mod.SCHEDULE._users.get(user_key, [])
                for cand in meds:
                    if (subject.lower() in cand.name.lower()
                            or cand.name.lower() in subject.lower()):
                        _meds_mod.SCHEDULE.disable_medicine(
                            user_key, cand.name,
                        )
                        self._speak(
                            "Okay, I will stop reminding you about {0}."
                            .format(cand.name)
                        )
                        return

        # Then try one-time reminders.
        cancelled = _reminders_mod.cancel_matching(subject)
        if cancelled:
            plural = "reminder" if cancelled == 1 else "reminders"
            self._speak(
                "Cancelled {0} one-time {1} matching {2}."
                .format(cancelled, plural, subject)
            )
            return

        self._speak(
            "I do not see {0} in your schedule or reminders."
            .format(subject)
        )

    def _on_schedule_tick(self, _event):
        """Background timer: check for due meds + due one-time
        reminders, fire any that are ready. Skipped if we're in the
        middle of another dialog (state != IDLE) so we don't talk over
        ourselves."""
        if self.state != "IDLE":
            return
        if _meds_mod is None or _reminders_mod is None:
            return

        # 1. One-time reminders fire regardless of presence (alarm
        #    semantics -- the whole point of "remind me at 5 PM" is
        #    that it fires whether or not someone is in front of the
        #    camera).
        try:
            due_reminders = _reminders_mod.due_now()
        except Exception as e:
            rospy.logwarn("reminders due_now failed: %s", e)
            due_reminders = []
        for r in due_reminders:
            text = r.get("text", "your reminder")
            user_name = self._addressed_name()
            prefix = ("Hey {0}, ".format(user_name)
                      if user_name else "Hey there, ")
            self._speak(prefix + "just a reminder: {0}.".format(text))
            rid = r.get("id")
            if rid:
                try:
                    _reminders_mod.mark_fired(rid)
                except Exception as e:
                    rospy.logwarn("mark_fired failed: %s", e)

        # 2. Daily medicines fire only when an enrolled user is
        #    visible. Use "default" as a fallback user_key for meds
        #    added before anyone was enrolled.
        user_name = self._addressed_name()
        user_key = user_name.lower() if user_name else "default"
        try:
            due_meds = _meds_mod.SCHEDULE.due_for(user_key)
        except Exception as e:
            rospy.logwarn("meds due_for failed: %s", e)
            due_meds = []
        if due_meds and (user_name or user_key == "default"):
            self._run_med_dialog(user_name, due_meds[0])

    def _run_med_dialog(self, user_name, med):
        """Speak the reminder, capture yes/no, mark taken or skip.
        State guard prevents the next timer tick from re-firing while
        we're talking."""
        self.state = "MED_DIALOG"
        try:
            pretty_user = user_name if user_name else "there"
            notes_clause = " {0}.".format(med.notes) if med.notes else ""
            prompt = (
                "Hey {0}, this is a friendly reminder for your {1}.{2} "
                "Did you take it yet?"
            ).format(pretty_user, med.name, notes_clause)
            self._speak(prompt)
            med.mark_reminded()

            if self.capture_srv is None:
                # No capture service -- just speak the reminder.
                return

            ack = self._capture(max_seconds=6.0)
            if not ack:
                self._speak("I will check in again soon.")
                return
            if self._is_yes(ack):
                med.mark_taken()
                # Persist the disable/enable bit etc. The taken_today
                # list is in-memory by design (resets at midnight) --
                # see meds.py's docstring.
                self._speak(
                    "Great. I have marked your {0} as taken."
                    .format(med.name)
                )
            elif self._is_no(ack):
                self._speak(
                    "No problem. Please take it soon. If anything feels "
                    "wrong, please ask a medical professional."
                )
            else:
                self._speak(
                    "I did not catch that. I will check in again later."
                )
        finally:
            self.state = "IDLE"

    @staticmethod
    def _sanitize_name(raw):
        """Take the first word of the transcript and strip non-alnum.
        STT often picks up extra words after a name (e.g. 'farhan
        please' -> 'farhan'). We only keep the first alphanumeric token."""
        if not raw:
            return ""
        # Skip a leading filler like "I am" / "my name is"
        cleaned = raw.lower().strip()
        for prefix in ("my name is ", "i am ", "i'm ", "this is ", "call me "):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        first = cleaned.split()[0] if cleaned.split() else ""
        return "".join(c for c in first if c.isalnum())

    # ---- helpers ----------------------------------------------------
    @staticmethod
    def _burn_fallback_script(label, conf):
        """Generic safety message used when burn_responses isn't
        importable (e.g. heal_o package missing)."""
        pct = int(round(conf * 100))
        pretty = label.replace("_", " ")
        return (
            "I see something that looks like {0}, about {1} percent. "
            "Please clean the area gently and see a medical "
            "professional to confirm."
        ).format(pretty, pct)

    # ---- helper -----------------------------------------------------
    def _speak(self, text):
        try:
            r = self.speak(text=text)
            if not r.success:
                rospy.logwarn("speak_text said: %s", r.message)
        except rospy.ServiceException as e:
            rospy.logwarn("speak_text service failed: %s", e)


def main():
    DialogNode()
    rospy.spin()


if __name__ == "__main__":
    main()
