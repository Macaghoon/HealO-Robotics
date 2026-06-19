#!/usr/bin/env python3
"""
vision_node.py
Heal-O vision processor.

Subscribes to /heal_o/image_raw and:
  1. Runs Haar face detection on every frame.
  2. Identifies the user when face_recognition is available and an
     enrolled user is present (falls back to "anyone" otherwise).
  3. Publishes a Presence message on /heal_o/presence at a throttled
     rate so downstream nodes (dialog_node, ambient handlers) react
     to people walking in/out.
  4. Caches the most recent frame so the ClassifyBurn service can
     run the MobileNetV2 classifier on demand without re-opening the
     camera.

ROS API:
  Subscribers:
    /heal_o/image_raw          (sensor_msgs/Image, BGR8)
  Publishers:
    /heal_o/presence           (heal_o_ros/Presence) at ~PRESENCE_HZ
  Services:
    classify_burn              (heal_o_ros/ClassifyBurn) -> ClassifyBurnResponse

  Parameters:
    ~presence_rate_hz          float (default 2.0) -- presence publish rate
    ~min_face_size             int   (default 60)  -- Haar min face size

Topic names in the source are absolute (/heal_o/*), so they stay
constant whether the node is launched standalone or inside the
<group ns="heal_o"> in foundation.launch. The classify_burn service
name is relative, so it resolves to /heal_o/classify_burn under
the launch group and to /classify_burn when run standalone.

Example (full stack):
  $ roslaunch heal_o_ros foundation.launch
  $ rostopic echo /heal_o/presence
  $ rosservice call /heal_o/classify_burn "image: {} use_latest_frame: true"
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

try:
    import cv2
except ImportError:
    cv2 = None

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Heal-O domain logic -- delegated to keep this node thin.
try:
    from heal_o import face_recog as heal_o_face
except Exception:
    heal_o_face = None

# In-process classifier (system Python 3.8) doesn't work on this rig
# because ai-edge-litert isn't installed there and the older TFLite
# runtime can't parse the model's FULLY_CONNECTED v12 opcode. We keep
# the import as a fallback but the real work happens in a long-running
# conda-env subprocess (see _BurnClassifierWorker below).
try:
    from heal_o import burn_classifier as heal_o_classifier
except Exception:
    heal_o_classifier = None

from heal_o_ros.msg import Presence
from heal_o_ros.srv import (
    ClassifyBurn, ClassifyBurnResponse,
    EnrollFace, EnrollFaceResponse,
)


# Where the conda env's Python lives (~has ai-edge-litert installed).
# Falls back to system Python if missing -- the user will see the
# FULLY_CONNECTED error message and know to install the runtime.
_CONDA_PYTHON = os.path.expanduser(
    "~/miniforge3/envs/heal_o/bin/python"
)
_WORKER_MODULE = "heal_o._burn_worker"
# Where to drop a temp JPEG between vision_node and the worker.
_TMP_FRAME_PATH = os.path.join(
    tempfile.gettempdir(), "heal_o_classify_frame.jpg"
)
_TMP_IDENT_PATH = os.path.join(
    tempfile.gettempdir(), "heal_o_identify_frame.jpg"
)
_TMP_ENROLL_DIR = os.path.join(
    tempfile.gettempdir(), "heal_o_enroll_frames"
)


class _BurnClassifierWorker(object):
    """Long-running subprocess that loads the TFLite model once in
    the conda env and answers JSON classify requests over stdin/stdout.

    Lazy: spawned on first classify call so the launch isn't slowed by
    the ~5 s model load when nobody asks for a burn check.
    """

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _spawn(self):
        if not os.path.isfile(_CONDA_PYTHON):
            raise RuntimeError(
                "conda python not found at {0}".format(_CONDA_PYTHON)
            )
        rospy.loginfo(
            "[burn-worker] spawning %s -m %s", _CONDA_PYTHON, _WORKER_MODULE,
        )
        env = os.environ.copy()
        # Make sure the worker can `import heal_o` from the repo root.
        env["PYTHONPATH"] = _REPO_ROOT + ":" + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [_CONDA_PYTHON, "-m", _WORKER_MODULE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,  # unbuffered binary pipes
        )
        # Wait for the worker's __ready__ marker (or for it to die).
        deadline = time.time() + 30.0
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                err = self.proc.stderr.read().decode("utf-8", "replace")
                raise RuntimeError(
                    "burn worker died during init (rc={0}): {1}"
                    .format(rc, err[:500])
                )
            if line.strip() == b"__ready__":
                rospy.loginfo("[burn-worker] ready")
                return
        raise RuntimeError("burn worker did not become ready in 30 s")

    def _ensure(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.proc is not None:
            rospy.logwarn(
                "[burn-worker] process exited (rc=%s); respawning",
                self.proc.poll(),
            )
            self.proc = None
        self._spawn()

    def classify_path(self, path):
        """Send one image path to the worker and parse its JSON reply.
        Returns the parsed dict from the worker (success/label/etc.)."""
        with self.lock:
            self._ensure()
            try:
                self.proc.stdin.write((path + "\n").encode("utf-8"))
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                # Worker probably crashed. Mark dead, try again once.
                rospy.logwarn(
                    "[burn-worker] pipe error (%s); will respawn", e,
                )
                self.proc = None
                return {
                    "success": False,
                    "label": "",
                    "confidence": 0.0,
                    "probabilities": {},
                    "message": "worker pipe error: {0}".format(e),
                }
            if not line:
                rc = self.proc.poll()
                err = self.proc.stderr.read().decode("utf-8", "replace")
                self.proc = None
                return {
                    "success": False,
                    "label": "",
                    "confidence": 0.0,
                    "probabilities": {},
                    "message": "worker died (rc={0}): {1}"
                    .format(rc, err[:200]),
                }
            try:
                return json.loads(line.decode("utf-8"))
            except Exception as e:
                return {
                    "success": False,
                    "label": "",
                    "confidence": 0.0,
                    "probabilities": {},
                    "message": "worker emitted bad JSON: {0!r}"
                    .format(line[:120]),
                }

    def shutdown(self):
        with self.lock:
            if self.proc is None:
                return
            try:
                self.proc.stdin.write(b"__quit__\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


class _FaceWorker(object):
    """Long-running conda-env subprocess that runs face_recognition
    (dlib) for both identification and enrollment. Same pattern as
    _BurnClassifierWorker but with a JSON command protocol since it
    handles multiple ops (identify, enroll, reload).

    Lazy spawn: created on first identify or enroll call so the launch
    isn't slowed by dlib's model load (~3 s) if face stuff is unused.
    """

    _WORKER_MODULE = "heal_o._face_worker"

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _spawn(self):
        if not os.path.isfile(_CONDA_PYTHON):
            raise RuntimeError(
                "conda python not found at {0}".format(_CONDA_PYTHON)
            )
        rospy.loginfo(
            "[face-worker] spawning %s -m %s",
            _CONDA_PYTHON, self._WORKER_MODULE,
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = _REPO_ROOT + ":" + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [_CONDA_PYTHON, "-m", self._WORKER_MODULE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        deadline = time.time() + 30.0
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                err = self.proc.stderr.read().decode("utf-8", "replace")
                raise RuntimeError(
                    "face worker died during init (rc={0}): {1}"
                    .format(rc, err[:500])
                )
            if line.strip() == b"__ready__":
                rospy.loginfo("[face-worker] ready")
                return
        raise RuntimeError("face worker did not become ready in 30 s")

    def _ensure(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.proc is not None:
            rospy.logwarn(
                "[face-worker] process exited (rc=%s); respawning",
                self.proc.poll(),
            )
            self.proc = None
        self._spawn()

    def _request(self, payload):
        """Send a JSON command, return the parsed JSON reply (or an
        error dict on pipe failure)."""
        with self.lock:
            self._ensure()
            try:
                self.proc.stdin.write((json.dumps(payload) + "\n").encode())
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                rospy.logwarn(
                    "[face-worker] pipe error (%s); will respawn", e,
                )
                self.proc = None
                return {"success": False, "message": "pipe error: {0}".format(e)}
            if not line:
                rc = self.proc.poll()
                err = self.proc.stderr.read().decode("utf-8", "replace")
                self.proc = None
                return {
                    "success": False,
                    "message": "worker died (rc={0}): {1}".format(rc, err[:200]),
                }
            try:
                return json.loads(line.decode("utf-8"))
            except Exception as e:
                return {
                    "success": False,
                    "message": "bad json: {0!r}".format(line[:120]),
                }

    def identify(self, path):
        """Returns a dict like {success, state, name, distance, message}."""
        return self._request({"cmd": "identify", "path": path})

    def enroll(self, name, paths):
        """Returns a dict like {success, saved, message}."""
        return self._request({"cmd": "enroll", "name": name, "paths": paths})

    def reload(self):
        return self._request({"cmd": "reload"})

    def shutdown(self):
        with self.lock:
            if self.proc is None:
                return
            try:
                self.proc.stdin.write(b'{"cmd":"quit"}\n')
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


NODE_NAME = "vision_node"
# Default image source is our own camera_node. On the Jupiter Robot 2,
# foundation_jupiter.launch overrides this to /usb_cam/image_raw so
# vision_node consumes the Jupiter camera driver's frames instead.
DEFAULT_IMAGE_TOPIC = "/heal_o/image_raw"
PRESENCE_TOPIC = "/heal_o/presence"
CLASSIFY_SERVICE = "classify_burn"


class VisionNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)

        if cv2 is None:
            raise RuntimeError("opencv-python (cv2) not available")

        self.presence_rate_hz = float(self._param("presence_rate_hz", 2.0))
        self.min_face_size = int(self._param("min_face_size", 60))
        self.image_topic = self._param("image_topic", DEFAULT_IMAGE_TOPIC)

        self.bridge = CvBridge()
        self.last_frame = None
        self.last_frame_lock = threading.Lock()
        self.last_publish = 0.0
        self.publish_period = 1.0 / max(0.1, self.presence_rate_hz)

        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        self.enrolled = {}
        if heal_o_face is not None and heal_o_face.is_available():
            self.enrolled = heal_o_face.load_enrolled() or {}
            if self.enrolled:
                rospy.loginfo(
                    "%s: face recognition ON (enrolled: %s)",
                    NODE_NAME, sorted(self.enrolled.keys()),
                )
            else:
                rospy.loginfo(
                    "%s: face recognition off (no enrolled users)",
                    NODE_NAME,
                )
        else:
            rospy.loginfo(
                "%s: face_recognition package unavailable -- presence "
                "will report 'anyone' / 'no_face' only",
                NODE_NAME,
            )

        self.presence_pub = rospy.Publisher(
            PRESENCE_TOPIC, Presence, queue_size=1,
        )
        rospy.Subscriber(
            self.image_topic, Image, self._on_image, queue_size=1,
        )
        rospy.Service(
            CLASSIFY_SERVICE, ClassifyBurn, self._handle_classify,
        )

        # Burn classifier runs in the conda env via a subprocess so the
        # TFLite model loads correctly (ai-edge-litert isn't in system
        # Python on this rig). Spawned lazily on the first classify call.
        self.burn_worker = _BurnClassifierWorker()
        rospy.on_shutdown(self.burn_worker.shutdown)

        # Face recognition (dlib face_recognition) also lives in the
        # conda env. Same subprocess pattern. Used by _classify_presence
        # AND the enroll_face service.
        self.face_worker = _FaceWorker()
        rospy.on_shutdown(self.face_worker.shutdown)

        rospy.Service("enroll_face", EnrollFace, self._handle_enroll)

        rospy.loginfo(
            "%s ready: subscribing %s, publishing %s @ %.1f Hz, "
            "service %s",
            NODE_NAME, self.image_topic, PRESENCE_TOPIC,
            self.presence_rate_hz, CLASSIFY_SERVICE,
        )

    def _param(self, key, default):
        return rospy.get_param("~{0}".format(key), default)

    def _on_image(self, msg):
        """Image callback. Cheap path: cache frame, throttle presence."""
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn_throttle(5.0, "imgmsg_to_cv2 failed: %s", e)
            return

        with self.last_frame_lock:
            self.last_frame = frame

        now = time.time()
        if now - self.last_publish < self.publish_period:
            return
        self.last_publish = now

        state, face_count = self._classify_presence(frame)
        out = Presence()
        out.state = state
        out.face_count = face_count
        out.stamp = rospy.Time.now()
        self.presence_pub.publish(out)

    def _classify_presence(self, frame):
        """Haar-first (cheap) to gate the expensive identification.
        When a face is visible, route the FRAME to the conda-env
        face worker for actual recognition. State values:
            no_face   -- nothing in frame
            anyone    -- face visible, nobody enrolled yet
            stranger  -- face visible, doesn't match any enrolled user
            <name>    -- matched enrolled user
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        if len(faces) == 0:
            return "no_face", 0

        # Send the frame to the worker for identification. Write to a
        # temp JPEG (the worker's protocol is path-based, same as
        # _burn_worker).
        try:
            cv2.imwrite(_TMP_IDENT_PATH, frame)
            result = self.face_worker.identify(_TMP_IDENT_PATH)
        except Exception as e:
            rospy.logwarn_throttle(5.0, "face worker error: %s", e)
            return "anyone", int(len(faces))

        if not result.get("success"):
            rospy.logwarn_throttle(
                5.0, "face identify failed: %s",
                result.get("message", "?"),
            )
            return "anyone", int(len(faces))

        state = result.get("state", "no_face")
        # If no enrolled users, worker returns "stranger" but we used
        # to call that "anyone". Keep "stranger" -- it's correct: a
        # face was seen, just not enrolled.
        return state, int(len(faces))

    def _handle_classify(self, request):
        """ClassifyBurn service handler.

        Routes the work to the conda-env worker subprocess so the
        TFLite model loads with the right runtime. Either uses the
        cached latest frame OR the image embedded in the request.
        """
        resp = ClassifyBurnResponse()

        if request.use_latest_frame:
            with self.last_frame_lock:
                frame = None if self.last_frame is None \
                    else self.last_frame.copy()
            if frame is None:
                resp.success = False
                resp.message = "no cached frame yet -- wait for camera"
                return resp
        else:
            try:
                frame = self.bridge.imgmsg_to_cv2(
                    request.image, desired_encoding="bgr8",
                )
            except Exception as e:
                resp.success = False
                resp.message = "imgmsg_to_cv2 failed: {0}".format(e)
                return resp

        # Write the frame to a temp JPEG and ask the worker.
        try:
            cv2.imwrite(_TMP_FRAME_PATH, frame)
        except Exception as e:
            resp.success = False
            resp.message = "frame write failed: {0}".format(e)
            return resp

        try:
            result = self.burn_worker.classify_path(_TMP_FRAME_PATH)
        except Exception as e:
            resp.success = False
            resp.message = "burn worker error: {0}".format(e)
            return resp

        # The worker emits exactly the keys we need; mirror them onto
        # the ROS response.
        probs = result.get("probabilities") or {}
        resp.success = bool(result.get("success", False))
        resp.label = str(result.get("label", "unknown"))
        resp.confidence = float(result.get("confidence", 0.0))
        resp.degree_1_prob = float(probs.get("degree_1", 0.0))
        resp.degree_2_prob = float(probs.get("degree_2", 0.0))
        resp.degree_3_prob = float(probs.get("degree_3", 0.0))
        resp.no_burn_prob = float(probs.get("no_burn", 0.0))
        resp.message = str(result.get("message", ""))
        return resp


    def _handle_enroll(self, request):
        """EnrollFace service handler. Captures `num_frames` from the
        cached camera stream (spaced 0.8 s apart so the user can move
        slightly), forwards them to the conda-env face worker for
        encoding, and saves the resulting stack as
        enrolled_users/<name>.npy via heal_o.face_recog.enroll_user.
        """
        resp = EnrollFaceResponse()
        name = (request.name or "").strip().lower()
        if not name or not name.replace("_", "").isalnum():
            resp.success = False
            resp.message = (
                "name must be non-empty alphanumeric (got {0!r})".format(
                    request.name,
                )
            )
            return resp

        num_frames = int(request.num_frames) if request.num_frames > 0 else 5
        num_frames = max(1, min(num_frames, 15))   # clamp for safety
        rospy.loginfo(
            "[enroll] capturing %d frames for %r", num_frames, name,
        )

        os.makedirs(_TMP_ENROLL_DIR, exist_ok=True)
        paths = []
        for i in range(num_frames):
            with self.last_frame_lock:
                frame = (
                    None if self.last_frame is None
                    else self.last_frame.copy()
                )
            if frame is None:
                resp.success = False
                resp.message = "no frame available yet -- camera not ready"
                return resp
            path = os.path.join(
                _TMP_ENROLL_DIR, "{0}_{1}.jpg".format(name, i),
            )
            try:
                cv2.imwrite(path, frame)
            except Exception as e:
                resp.success = False
                resp.message = "frame write failed: {0}".format(e)
                return resp
            paths.append(path)
            rospy.loginfo("[enroll] captured frame %d/%d -> %s",
                          i + 1, num_frames, os.path.basename(path))
            # Space the captures so the user can move slightly between
            # them; this gives more varied encodings -> more robust
            # recognition.
            if i < num_frames - 1:
                rospy.sleep(0.8)

        # Hand off to the conda-env worker for encoding + save.
        result = self.face_worker.enroll(name, paths)
        resp.success = bool(result.get("success", False))
        resp.saved_encodings = int(result.get("saved", 0))
        resp.message = str(result.get("message", ""))
        if resp.success:
            rospy.loginfo(
                "[enroll] saved %d encodings for %r",
                resp.saved_encodings, name,
            )
        else:
            rospy.logwarn("[enroll] failed: %s", resp.message)
        return resp


def main():
    VisionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
