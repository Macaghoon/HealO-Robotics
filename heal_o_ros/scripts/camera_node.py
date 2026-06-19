#!/usr/bin/env python3
"""
camera_node.py
Heal-O camera publisher.

Opens the Logitech C270 (or whichever camera is at ROBOT_CAMERA_INDEX
in heal_o.config) via OpenCV and publishes BGR8 frames on
  /heal_o/image_raw   (sensor_msgs/Image)
at a configurable rate (default 10 Hz).

Why a dedicated node: the camera device is single-claim under V4L2 --
no two components can open /dev/video* concurrently. Centralising the
capture here means vision_node, dialog_node, and any future consumer
all read the same frames as ROS messages instead of fighting for the
device.

ROS API:
  ~video_device       int or string (default 2 = /dev/video2)
  ~image_width        int (default 640)
  ~image_height       int (default 480)
  ~fps                float (default 10.0)
  ~camera_frame_id    string (default "heal_o_camera")

Example usage:
  $ rosrun heal_o_ros camera_node.py _fps:=5
  $ rostopic hz /heal_o/image_raw                # should match fps
"""

import os
import sys

import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

try:
    import cv2
    CV2_IMPORT_ERROR = ""
except ImportError as exc:
    cv2 = None
    CV2_IMPORT_ERROR = str(exc)

# Make the existing heal_o Python package importable from inside the
# rospy node. Path resolves to the repo root regardless of where this
# script is invoked from (workspace install vs. devel).
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from heal_o import config as heal_o_config
    DEFAULT_VIDEO_INDEX = heal_o_config.ROBOT_CAMERA_INDEX
except Exception:
    # If the heal_o package fails to import (e.g. running in system
    # python without the conda deps), fall back to a safe default.
    DEFAULT_VIDEO_INDEX = 2


NODE_NAME = "camera_node"
TOPIC = "/heal_o/image_raw"


class CameraNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)

        if CV2_IMPORT_ERROR:
            raise RuntimeError(
                "opencv-python (cv2) not available: {0}".format(CV2_IMPORT_ERROR)
            )

        self.video_device = self._param("video_device", DEFAULT_VIDEO_INDEX)
        self.image_width = int(self._param("image_width", 640))
        self.image_height = int(self._param("image_height", 480))
        self.fps = float(self._param("fps", 10.0))
        self.frame_id = self._param("camera_frame_id", "heal_o_camera")

        self.bridge = CvBridge()
        self.publisher = rospy.Publisher(TOPIC, Image, queue_size=1)
        self.cap = None

        self._open_camera()
        rospy.on_shutdown(self._shutdown)

        rospy.loginfo(
            "%s publishing %sx%s @ %.1f Hz from device %s to %s",
            NODE_NAME, self.image_width, self.image_height,
            self.fps, self.video_device, TOPIC,
        )

    def _param(self, key, default):
        return rospy.get_param("~{0}".format(key), default)

    def _capture_source(self):
        """Accept either an integer index or a /dev/videoN string."""
        v = self.video_device
        if isinstance(v, int):
            return v
        s = str(v).strip()
        if s.isdigit():
            return int(s)
        base = os.path.basename(s)
        if base.startswith("video") and base[5:].isdigit():
            return int(base[5:])
        return s

    def _open_camera(self):
        src = self._capture_source()
        # CAP_V4L2 matches heal_o.camera._open_robot_camera so behaviour
        # stays identical to the non-ROS run path.
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(
                "failed to open camera device {0}".format(self.video_device)
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

    def _silence_libjpeg(self):
        """Redirect fd 2 to /dev/null so libjpeg-turbo's chatty
        'Corrupt JPEG data' warnings don't drown out the rest of the
        launch output. rospy logging uses its own channel (not raw
        stderr), so this only silences the C-level libjpeg messages.
        Set HEAL_O_KEEP_STDERR=1 to bypass."""
        if os.environ.get("HEAL_O_KEEP_STDERR") == "1":
            return
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
        except OSError as e:
            rospy.logwarn("could not silence fd 2: %s", e)

    def spin(self):
        self._silence_libjpeg()
        rate = rospy.Rate(self.fps if self.fps > 0 else 10.0)
        while not rospy.is_shutdown():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                rospy.logwarn_throttle(
                    5.0, "%s: failed to read frame from %s",
                    NODE_NAME, self.video_device,
                )
                rate.sleep()
                continue

            msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = self.frame_id
            self.publisher.publish(msg)
            rate.sleep()

    def _shutdown(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        rospy.loginfo("%s released camera device", NODE_NAME)


def main():
    CameraNode().spin()


if __name__ == "__main__":
    main()
