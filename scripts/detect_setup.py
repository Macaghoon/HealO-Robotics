"""
detect_setup.py
Run this ON THE ROBOT. It reports what camera and software the robot
has, so the camera module can be built for the real hardware instead
of guessing.

Run:  python3 scripts/detect_setup.py

Then send the whole output back.
"""

import os
import shutil
import subprocess


def run(cmd):
    """Run a shell command, return its output or an error note."""
    try:
        out = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=15
        )
        return (out.stdout + out.stderr).strip()
    except Exception as e:
        return f"(could not run: {e})"


def section(title):
    print("\n" + "=" * 55)
    print(title)
    print("=" * 55)


print("HEAL-O ROBOT SETUP DETECTION")
print("Send everything below back.")

# 1. Video devices (plain USB / built-in cameras)
section("1. Video devices (/dev/video*)")
vids = run("ls -l /dev/video* 2>/dev/null")
print(vids if vids else "No /dev/video* devices found.")

# 2. Intel RealSense depth camera?
section("2. Intel RealSense check")
if shutil.which("rs-enumerate-devices"):
    print(run("rs-enumerate-devices -s"))
else:
    print("rs-enumerate-devices command not found "
          "(likely NOT a RealSense, or SDK not installed).")
try:
    import pyrealsense2  # noqa
    print("pyrealsense2 Python module: INSTALLED")
except Exception:
    print("pyrealsense2 Python module: not installed")

# 3. Other depth cameras (Orbbec / Astra are common on edu robots)
section("3. Other camera hardware (USB list)")
print(run("lsusb | grep -i -E 'camera|realsense|orbbec|astra|depth|webcam' "
          "|| echo 'no obvious camera in lsusb'"))

# 4. ROS installed?
section("4. ROS check")
ros1 = run("rosversion -d 2>/dev/null")
ros2 = run("ros2 --version 2>/dev/null || printenv ROS_DISTRO")
print(f"ROS 1 (rosversion): {ros1 if ros1 else 'not found'}")
print(f"ROS 2 / ROS_DISTRO: {ros2 if ros2 else 'not found'}")
print(f"ROS_DISTRO env var: {os.environ.get('ROS_DISTRO', '(unset)')}")

# 5. ROS camera topics (only works if ROS is running)
section("5. ROS camera topics")
topics = run("ros2 topic list 2>/dev/null | grep -i -E 'image|camera' "
             "|| rostopic list 2>/dev/null | grep -i -E 'image|camera' "
             "|| echo 'no ROS camera topics (ROS may not be running)'")
print(topics)

# 6. OpenCV quick open test
section("6. OpenCV camera open test (indexes 0-3)")
try:
    import cv2
    for i in range(4):
        cap = cv2.VideoCapture(i)
        ok = cap is not None and cap.isOpened()
        if ok:
            r, _ = cap.read()
            print(f"  index {i}: OPENS, frame read = {r}")
        else:
            print(f"  index {i}: not available")
        if cap:
            cap.release()
except Exception as e:
    print(f"OpenCV not usable: {e}")

print("\n" + "=" * 55)
print("DONE. Copy ALL of the above and send it back.")
print("=" * 55)
