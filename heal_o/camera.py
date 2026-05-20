"""
camera.py
Heal-O camera module. (Linux build.)

Covers two jobs from the system architecture (section 3):

  /camera_node    -> capture_image()   : grab one frame, save it.
                                          Week 4 feeds this to the burn
                                          classifier.
  /presence_node  -> detect_presence() : is a person in front of the
                                          robot? Used for the greeting
                                          flow (section 6.1).

Presence detection here is intentionally SIMPLE (face detection with
OpenCV's built-in Haar cascade). The project rule (section 1, scope)
is: keep it controlled and demo-predictable, not advanced.

Demo-safe behaviour (section 9 Backup Plan):
- If no camera is found, capture_image() falls back to a prepared
  demo image from demo_images/ so the demo never dead-ends.
"""

import os
import time

try:
    import cv2
    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

# ---------------------------------------------------------------------------
# Robot camera config -- ONE source of truth for the whole project.
# capture.py and live_view.py import these so they cannot drift.
#
# ROBOT_CAMERA_INDEX is the cv2.VideoCapture index that maps to the robot's
# USB webcam (Logitech C270). The HP Full-HD camera built into the laptop
# lives at indexes 0/2 -- we deliberately do NOT use those.
#
# ROBOT_CAMERA_NAME_HINT is checked at open time against the kernel's
# device name; if the opened device does not contain this string, a loud
# warning is printed so a wrong index can never silently use the laptop cam.
# ---------------------------------------------------------------------------
ROBOT_CAMERA_INDEX = 2
# Kernel reports the Logitech C270 by its USB ID, not its product name,
# in /sys/class/video4linux/video*/name. So we match on that.
# (046d = Logitech vendor, 0825 = C270 product.)
ROBOT_CAMERA_NAME_HINT = "046d:0825"

# Folder where prepared demo images live (section 9: always have backups).
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEMO_DIR = os.path.join(_PROJECT_ROOT, "demo_images")
_CAPTURES_DIR = os.path.join(_PROJECT_ROOT, "captures")
_CAPTURE_PATH = os.path.join(_CAPTURES_DIR, "camera_capture.jpg")
os.makedirs(_CAPTURES_DIR, exist_ok=True)


def _device_name(index):
    """Read the kernel's product name for /dev/video<index>, or '' if unknown."""
    path = f"/sys/class/video4linux/video{index}/name"
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def _open_robot_camera(index):
    """
    Open the camera at `index` with settings that work for the C270 on a
    shared USB hub (V4L2 backend + MJPG to avoid bandwidth starvation).
    Returns the VideoCapture, opened or not.
    """
    if not _CV2_AVAILABLE:
        return None
    # CAP_V4L2 forces the Video4Linux2 backend; the default (CAP_ANY) can
    # pick GStreamer and stall on shared USB hubs.
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def _warn_if_wrong_camera(index):
    """Print a loud warning if /dev/video<index> isn't the robot camera."""
    name = _device_name(index)
    if not name:
        return  # can't tell (e.g. running off-Linux); silently proceed
    if ROBOT_CAMERA_NAME_HINT.lower() not in name.lower():
        print("=" * 60)
        print(f"[camera] WARNING: opened /dev/video{index} = '{name}'")
        print(f"[camera] Expected the robot camera ('{ROBOT_CAMERA_NAME_HINT}').")
        print("[camera] You may be using the LAPTOP camera by mistake.")
        print("[camera] Fix: update ROBOT_CAMERA_INDEX in heal_o/camera.py")
        print("=" * 60)


class Camera:
    def __init__(self, camera_index=ROBOT_CAMERA_INDEX):
        """
        camera_index defaults to the robot's USB camera (see
        ROBOT_CAMERA_INDEX above). Override only for testing.
        """
        self.camera_index = camera_index
        self.available = False

        if not _CV2_AVAILABLE:
            print("[camera] OpenCV not installed. Run: pip3 install opencv-python")
            return

        # Load the built-in face detector once.
        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # Probe whether the camera actually opens AND warn if it's the wrong one.
        cap = _open_robot_camera(self.camera_index)
        if cap is not None and cap.isOpened():
            self.available = True
            name = _device_name(self.camera_index)
            print(f"[camera] Using /dev/video{self.camera_index}"
                  f"{f' ({name})' if name else ''}")
            _warn_if_wrong_camera(self.camera_index)
            cap.release()
        else:
            print(f"[camera] No camera at index {self.camera_index}. "
                  f"Will use demo images as fallback (section 9).")

    # ---- /camera_node ----
    def capture_image(self, save_path=None):
        """
        Capture one frame and save it. Returns the saved file path.
        If no camera, returns a prepared demo image instead so the
        demo still works.
        """
        save_path = save_path or _CAPTURE_PATH

        if self.available:
            cap = _open_robot_camera(self.camera_index)
            # Let the camera warm up (first frames are often dark/blurry).
            for _ in range(5):
                cap.read()
                time.sleep(0.05)
            ok, frame = cap.read()
            cap.release()
            if ok:
                cv2.imwrite(save_path, frame)
                print(f"[camera] Captured frame -> {save_path}")
                return save_path
            print("[camera] Capture failed, using demo fallback.")

        return self._fallback_image()

    def _fallback_image(self):
        """Return the first prepared demo image, if any."""
        if os.path.isdir(_DEMO_DIR):
            files = sorted(
                f for f in os.listdir(_DEMO_DIR)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if files:
                path = os.path.join(_DEMO_DIR, files[0])
                print(f"[camera] Using prepared demo image: {path}")
                return path
        print("[camera] No camera and no demo image available.")
        print("[camera] Put a test image in the demo_images/ folder.")
        return None

    # ---- /presence_node ----
    def detect_presence(self):
        """
        Returns True if at least one face is visible right now.
        Used by the greeting flow: when a user is detected, Heal-O
        greets them (section 6.1).
        """
        if not self.available:
            # No camera: presence cannot be detected. The greeting flow
            # should fall back to greeting at startup instead.
            return False

        cap = _open_robot_camera(self.camera_index)
        for _ in range(5):
            cap.read()
            time.sleep(0.05)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        present = len(faces) > 0
        print(f"[camera] Presence check: "
              f"{'person detected' if present else 'no one detected'} "
              f"({len(faces)} face(s))")
        return present


# Shared camera instance the rest of the project imports.
camera = Camera()


if __name__ == "__main__":
    print("=== Heal-O camera test ===")
    print(f"Camera available: {camera.available}\n")

    print("1) Presence detection test")
    present = camera.detect_presence()
    print(f"   Result: {'someone is there' if present else 'no one detected'}\n")

    print("2) Image capture test")
    path = camera.capture_image()
    print(f"   Saved/selected image: {path}\n")

    print("=== Test complete ===")
    if not camera.available:
        print("No camera detected here (normal in a server/sandbox).")
        print("On your machine with a webcam connected, run this again.")
