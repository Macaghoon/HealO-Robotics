#!/usr/bin/env python3
"""
preview_node.py
Heal-O "what the robot sees" window.

Subscribes to /heal_o/image_raw and /heal_o/presence, runs a cheap
Haar face detection for visual face boxes, and displays an annotated
window via cv2.imshow.

Why a dedicated node instead of `image_view`: the demo benefits from
seeing the current presence state ("USER: FARHAN" / "stranger" /
"no_face") and face boxes overlaid on the frame. `image_view` only
shows the raw image stream with no overlays.

cv2 GUI threading caveat: cv2.imshow / waitKey must run on the SAME
thread. Image-callback threads in rospy are NOT the main thread, so
the callback only updates a shared `latest` buffer; rendering happens
in the main thread's spin loop. This mirrors the
heal_o.preview.push() / tick() split from the non-ROS version.

ROS API:
  Subscribers:
    /heal_o/image_raw          (sensor_msgs/Image)
    /heal_o/presence           (heal_o_ros/Presence)

  Parameters:
    ~window_name               string (default "Heal-O: what the robot sees")
    ~display_fps               float  (default 15.0)
    ~min_face_size             int    (default 60) -- Haar minSize edge

Skipped silently when:
  - cv2 is not importable
  - $DISPLAY (or $WAYLAND_DISPLAY) is not set (e.g. plain SSH)
  - HEAL_O_NO_PREVIEW=1 is exported

Example:
  $ rosrun heal_o_ros preview_node.py
  # (A window opens once camera_node starts publishing.
  #  Press 'q' inside the window or Ctrl-C in the terminal to close.)
"""

import os
import sys
import threading

import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from heal_o_ros.msg import Presence


NODE_NAME = "preview_node"
DEFAULT_IMAGE_TOPIC = "/heal_o/image_raw"
PRESENCE_TOPIC = "/heal_o/presence"


def _has_display():
    if os.environ.get("HEAL_O_NO_PREVIEW") == "1":
        return False
    return bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


# Per-state colour scheme matches the original heal_o.preview overlay.
_STATE_COLOR = {
    "no_face":  (140, 140, 140),    # grey
    "anyone":   (0, 200, 0),        # green
    "stranger": (0, 140, 240),      # orange
    "_user":    (0, 200, 0),        # green for any enrolled name
}


def _color_for(state):
    if state in _STATE_COLOR:
        return _STATE_COLOR[state]
    # An enrolled name (e.g. "farhan") -> _user colour.
    return _STATE_COLOR["_user"]


class PreviewNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)

        if not _CV2:
            raise RuntimeError("opencv-python (cv2) not available")
        if not _has_display():
            rospy.logwarn(
                "%s: no DISPLAY (and not HEAL_O_NO_PREVIEW=1) -- "
                "preview disabled silently.",
                NODE_NAME,
            )
            # We still init the node so foundation.launch doesn't error,
            # but we never open a window. The node just sleeps.
            self.enabled = False
        else:
            self.enabled = True

        self.window_name = self._param(
            "window_name", "Heal-O: what the robot sees",
        )
        self.display_fps = float(self._param("display_fps", 15.0))
        self.min_face_size = int(self._param("min_face_size", 60))
        # Same image_topic param as vision_node, so the preview window
        # follows whatever camera source the rest of the stack uses
        # (/heal_o/image_raw on the laptop, /usb_cam/image_raw on Jupiter).
        self.image_topic = self._param("image_topic", DEFAULT_IMAGE_TOPIC)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_state = "no_face"
        self.latest_face_count = 0

        # Haar cascade for fast face boxes (independent of vision_node's
        # detection; cheap to run on the preview rate).
        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml",
        )
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        rospy.Subscriber(
            self.image_topic, Image, self._on_image, queue_size=1,
        )
        rospy.Subscriber(
            PRESENCE_TOPIC, Presence, self._on_presence, queue_size=1,
        )

        rospy.on_shutdown(self._shutdown)
        rospy.loginfo(
            "%s ready (enabled=%s, window=%r, fps=%.1f)",
            NODE_NAME, self.enabled, self.window_name, self.display_fps,
        )

    def _param(self, key, default):
        return rospy.get_param("~{0}".format(key), default)

    def _on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn_throttle(5.0, "imgmsg_to_cv2 failed: %s", e)
            return
        with self.lock:
            self.latest_frame = frame

    def _on_presence(self, msg):
        with self.lock:
            self.latest_state = msg.state or "no_face"
            self.latest_face_count = int(msg.face_count)

    def _render_one(self, frame, state, face_count):
        """Draw the overlay onto `frame` (in-place) and return it."""
        h, w = frame.shape[:2]
        color = _color_for(state)

        # Run Haar detection so we can draw boxes around faces.
        # Throttled by min_face_size to keep this cheap.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        for (x, y, fw, fh) in faces:
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)

        # Top banner: presence state + face count.
        banner_h = 40
        cv2.rectangle(frame, (0, 0), (w, banner_h), (0, 0, 0), -1)
        label = (
            "USER: {0}".format(state.upper())
            if state not in ("no_face", "anyone", "stranger")
            else state.upper().replace("_", " ")
        )
        cv2.putText(
            frame, label, (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
        )
        cv2.putText(
            frame,
            "faces: {0}".format(face_count),
            (w - 130, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2,
        )

        # Bottom hint
        cv2.putText(
            frame, "press q to close",
            (15, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1,
        )
        return frame

    def spin(self):
        if not self.enabled:
            rospy.spin()
            return

        rate = rospy.Rate(self.display_fps if self.display_fps > 0 else 10.0)
        while not rospy.is_shutdown():
            with self.lock:
                frame = (
                    None if self.latest_frame is None
                    else self.latest_frame.copy()
                )
                state = self.latest_state
                face_count = self.latest_face_count

            if frame is not None:
                annotated = self._render_one(frame, state, face_count)
                cv2.imshow(self.window_name, annotated)
                # waitKey is required to actually pump the GUI loop.
                # 'q' closes the window AND signals ROS to shutdown so
                # the rest of the stack tears down cleanly.
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    rospy.loginfo("[preview] q pressed -- shutting down node")
                    rospy.signal_shutdown("preview quit")
                    break

            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break

    def _shutdown(self):
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def main():
    PreviewNode().spin()


if __name__ == "__main__":
    main()
