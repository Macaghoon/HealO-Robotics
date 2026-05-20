"""
capture.py
Headless camera capture for the robot (SSH, no screen).

Runs ON THE ROBOT. Opens the robot's USB camera, grabs one frame,
saves it to a file. No window -- works fine over plain SSH.

You then copy the saved image back to your laptop to look at it.

Run on the robot from the project root:
    python3 scripts/capture.py

Optional: capture several frames a second apart, so you can pick
the clearest one (useful since you cannot see a live preview):
    python3 scripts/capture.py 5      <- saves 5 frames
"""

import os
import sys
import time

# Make the heal_o package importable when this script is run from anywhere.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    import cv2
except Exception:
    print("OpenCV not installed on the robot. Run: pip3 install opencv-python")
    sys.exit(1)

# Single source of truth -- robot camera index lives in heal_o/camera.py.
from heal_o.camera import (
    ROBOT_CAMERA_INDEX as CAMERA_INDEX,
    _open_robot_camera,
    _warn_if_wrong_camera,
)

OUT_DIR = os.path.join(_PROJECT_ROOT, "captures")
os.makedirs(OUT_DIR, exist_ok=True)

# How many frames to grab (default 1).
count = 1
if len(sys.argv) > 1:
    try:
        count = max(1, int(sys.argv[1]))
    except ValueError:
        pass

cap = _open_robot_camera(CAMERA_INDEX)
if cap is None or not cap.isOpened():
    print(f"Could not open camera at index {CAMERA_INDEX} on the robot.")
    print("Checks:")
    print(" - is another program already using the camera?")
    print(" - did you run this ON THE ROBOT (not your laptop)?")
    sys.exit(1)

# Loud warning if this index is actually the laptop camera.
_warn_if_wrong_camera(CAMERA_INDEX)

print(f"Camera opened. Capturing {count} frame(s)...")

# Warm the camera up; the first few frames are usually dark/blurry.
for _ in range(10):
    cap.read()
    time.sleep(0.05)

saved = []
for i in range(count):
    ok, frame = cap.read()
    if not ok:
        print(f"Frame {i+1}: capture failed.")
        continue
    path = os.path.join(OUT_DIR, f"capture_{i+1:02d}.jpg")
    cv2.imwrite(path, frame)
    h, w = frame.shape[:2]
    print(f"Frame {i+1}: saved {path}  ({w}x{h})")
    saved.append(path)
    if count > 1:
        time.sleep(1.0)  # space them out so they differ

cap.release()

print("\nDone.")
if saved:
    print("Saved files:")
    for p in saved:
        print("  " + p)
    print("\nNow copy them to your laptop to view. From your LAPTOP run:")
    print("  scp 'USER@ROBOT_IP:~/heal_o/captures/*.jpg' .")
    print("(replace USER and ROBOT_IP with your robot login)")
else:
    print("No frames saved -- camera opened but returned no image.")
