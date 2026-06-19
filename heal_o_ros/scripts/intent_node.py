#!/usr/bin/env python3
"""
intent_node.py
Heal-O intent classifier.

Subscribes to /heal_o/transcript and runs the same parse_intent
logic as the non-ROS robot loop. Publishes a Heal-O Intent message
on /heal_o/intent for dialog_node to dispatch.

Why a separate node from STT: classification is cheap and pure,
but is the part most likely to change as the team tunes patterns
(see CLAUDE.md FORGET/SCHEDULE/REMEMBER ordering). Isolating it
lets us swap intent strategies (regex / classifier / LLM) without
touching the mic path.

ROS API:
  Subscribers:
    /heal_o/transcript    (std_msgs/String)
  Publishers:
    /heal_o/intent        (heal_o_ros/Intent)

Example:
  $ rosrun heal_o_ros intent_node.py
  $ rostopic pub -1 /heal_o/transcript std_msgs/String "data: 'see this burn'"
  # /heal_o/intent -> name: "CAMERA"  command: "see this burn"
"""

import os
import sys

import rospy
from std_msgs.msg import String

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from heal_o.robot import parse_intent
from heal_o_ros.msg import Intent


NODE_NAME = "intent_node"
TRANSCRIPT_TOPIC = "/heal_o/transcript"
INTENT_TOPIC = "/heal_o/intent"


class IntentNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)
        self.intent_pub = rospy.Publisher(INTENT_TOPIC, Intent, queue_size=4)
        rospy.Subscriber(
            TRANSCRIPT_TOPIC, String, self._on_transcript, queue_size=4,
        )
        rospy.loginfo(
            "%s ready: %s -> parse_intent -> %s",
            NODE_NAME, TRANSCRIPT_TOPIC, INTENT_TOPIC,
        )

    def _on_transcript(self, msg):
        text = (msg.data or "").strip()
        if not text:
            return
        name = parse_intent(text)
        out = Intent()
        out.name = name
        out.command = text
        out.stamp = rospy.Time.now()
        rospy.loginfo("[intent] %r -> %s", text, name)
        self.intent_pub.publish(out)


def main():
    IntentNode()
    rospy.spin()


if __name__ == "__main__":
    main()
