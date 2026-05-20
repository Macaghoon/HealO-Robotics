"""
live_view.py
Live window showing what the robot camera sees, with face-detection
boxes drawn on top so you can verify presence detection in real time.

Your robot's camera is a plain USB webcam (HP Full-HD Camera) on
index 0, confirmed by detect_setup.py. This script is set for that.

Run ON THE ROBOT, in a desktop session (it opens a window):
    python3 scripts/live_view.py

Controls (click the video window first, then press):
    q  = quit
    s  = save the current frame to captures/camera_capture.jpg
"""

import os
import sys

# Make the heal_o package importable when this script is run from anywhere.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    import cv2
except Exception:
    print("OpenCV not installed. Run: pip3 install opencv-python")
    sys.exit(1)

# Single source of truth -- robot camera index lives in heal_o/camera.py.
from heal_o.camera import (
    ROBOT_CAMERA_INDEX as CAMERA_INDEX,
    _open_robot_camera,
    _warn_if_wrong_camera,
)

_CAPTURES_DIR = os.path.join(_PROJECT_ROOT, "captures")
os.makedirs(_CAPTURES_DIR, exist_ok=True)
SAVE_PATH = os.path.join(_CAPTURES_DIR, "camera_capture.jpg")

cascade_path = os.path.join(
    cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
)
face_cascade = cv2.CascadeClassifier(cascade_path)

cap = _open_robot_camera(CAMERA_INDEX)
if cap is None or not cap.isOpened():
    print(f"Could not open camera at index {CAMERA_INDEX}.")
    print("Checks:")
    print(" - is another program already using the camera?")
    print(" - are you running this ON the robot (not over plain SSH)?")
    sys.exit(1)

# Loud warning if this index is actually the laptop camera.
_warn_if_wrong_camera(CAMERA_INDEX)

print("Live view started.")
print("Click the video window, then: q = quit, s = save a frame.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Lost the camera feed.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    # Draw a green box + label around each detected face.
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(frame, "person", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    # Status banner so you can see presence detection live.
    status = f"Presence: {'YES' if len(faces) else 'no'}  ({len(faces)} face)"
    colour = (0, 180, 0) if len(faces) else (0, 0, 255)
    cv2.putText(frame, status, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)

    cv2.imshow("Heal-O - what the robot sees", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("Quit.")
        break
    if key == ord("s"):
        cv2.imwrite(SAVE_PATH, frame)
        print(f"Saved current frame -> {SAVE_PATH}")

cap.release()
cv2.destroyAllWindows()
