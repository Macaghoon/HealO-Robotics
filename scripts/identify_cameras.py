"""
identify_cameras.py
Takes one photo from EACH working camera and saves them with clear
names, so you can open them and see which is the robot's camera.

Run on your laptop (the robot camera is plugged in by USB):
    python3 scripts/identify_cameras.py

Then open the images in the cam_test/ folder. One will show your
laptop's view (probably your face / your room from the laptop lid).
The other shows whatever the ROBOT's camera is pointed at.

Tip: BEFORE running, point the robot's camera at something obvious
and different -- like your hand, or a piece of paper with "ROBOT"
written on it. Then it is instantly obvious which image is which.
"""

import os
import time
import cv2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(_PROJECT_ROOT, "cam_test")
os.makedirs(OUT, exist_ok=True)

print("Taking one photo from each working camera...\n")
print("(Tip: hold something in front of the ROBOT camera so you")
print(" can recognise it in the photos.)\n")
time.sleep(2)

found_any = False
for i in range(6):
    cap = cv2.VideoCapture(i)
    if not (cap and cap.isOpened()):
        if cap:
            cap.release()
        continue

    # Warm up.
    for _ in range(8):
        cap.read()
        time.sleep(0.05)

    ok, frame = cap.read()
    if ok:
        h, w = frame.shape[:2]
        path = os.path.join(OUT, f"camera_{i}.jpg")
        # Write the index number ONTO the image so it cannot be confused.
        cv2.putText(frame, f"CAMERA {i}", (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imwrite(path, frame)
        print(f"  Camera {i}: photo saved -> {path}   ({w}x{h})")
        found_any = True
    else:
        print(f"  Camera {i}: opened but no picture")
    cap.release()

print()
if found_any:
    print("Now open the images in the cam_test/ folder.")
    print("The one showing what the ROBOT camera points at -> that")
    print("is your robot camera number.")
    print()
    print("Put that number into heal_o/camera.py -- ONE place only:")
    print("    ROBOT_CAMERA_INDEX = THATNUMBER")
    print("Every script that uses the robot camera imports this constant,")
    print("so updating it here makes capture.py, live_view.py, and main.py")
    print("all follow automatically.")
else:
    print("No cameras could take a photo.")
