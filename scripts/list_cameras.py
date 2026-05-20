"""
list_cameras.py
Tiny tool: shows every camera this computer can see, and its number.

Run it WHERE you are running your code (your laptop):
    python3 scripts/list_cameras.py

It tries camera numbers 0 to 5 and tells you which ones work.
Then you just put the working number into your code.
"""

import cv2

print("Checking camera numbers 0 to 5...\n")

found = []
for i in range(6):
    cap = cv2.VideoCapture(i)
    if cap is not None and cap.isOpened():
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            print(f"  Camera {i}: WORKS  ({w} x {h})")
            found.append(i)
        else:
            print(f"  Camera {i}: opens but no picture")
    else:
        print(f"  Camera {i}: nothing here")
    if cap:
        cap.release()

print()
if not found:
    print("No cameras found at all.")
elif len(found) == 1:
    print(f"Only one camera: number {found[0]}.")
    print("If this is the wrong one, the camera you want is NOT")
    print("connected to this computer.")
else:
    print(f"Multiple cameras found: {found}")
    print("Try each number to see which is the one you want.")
    print("Usually the built-in laptop camera is 0, and a")
    print("plugged-in USB camera is a higher number.")
