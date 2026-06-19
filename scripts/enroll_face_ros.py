#!/usr/bin/env python3
"""
scripts/enroll_face_ros.py
Manually enroll a face by calling the running ROS stack.

Why a separate CLI rather than the voice REGISTER intent: STT
mishears names ("farhan" -> "carmen" / "fardin" / ...). Typing the
name eliminates that source of error.

Usage:
    # In one terminal: start the robot
    roslaunch heal_o_ros foundation.launch

    # In another terminal:
    python scripts/enroll_face_ros.py <name> [--frames N]

    # Example:
    python scripts/enroll_face_ros.py farhan
    python scripts/enroll_face_ros.py farhan --frames 8

The script connects to the running ROS master, calls the
/heal_o/enroll_face service, prints the result, and exits.
"""

import argparse
import os
import sys

import rospy

# Make heal_o_ros msg/srv types importable when this script is run
# from inside the workspace.
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from heal_o_ros.srv import EnrollFace
except ImportError as exc:
    print(
        "ERROR: cannot import heal_o_ros. Did you source the workspace?\n"
        "  source {0}/catkin_ws/devel/setup.bash".format(_REPO_ROOT)
    )
    print("Underlying error:", exc)
    sys.exit(1)


_CANDIDATE_SERVICES = (
    "/heal_o/enroll_face",   # when launched via foundation.launch (namespaced)
    "/enroll_face",           # when vision_node is run standalone
)


def _find_service(timeout_per_candidate=3.0):
    for svc in _CANDIDATE_SERVICES:
        try:
            rospy.wait_for_service(svc, timeout=timeout_per_candidate)
            return svc
        except rospy.ROSException:
            continue
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="user name (alphanumeric)")
    ap.add_argument(
        "--frames", type=int, default=5,
        help="how many frames to capture for the encoding stack (default 5)",
    )
    args = ap.parse_args()

    cleaned = "".join(c for c in args.name.lower() if c.isalnum())
    if not cleaned:
        print("ERROR: name must contain at least one alphanumeric character")
        sys.exit(2)
    if cleaned != args.name.lower():
        print("Note: name normalised to {0!r}".format(cleaned))

    rospy.init_node("enroll_face_cli", anonymous=True, disable_signals=True)

    print("[enroll] waiting for enroll_face service ...")
    svc = _find_service(timeout_per_candidate=3.0)
    if svc is None:
        print(
            "ERROR: enroll_face service not found.\n"
            "Make sure foundation.launch is running and the workspace is "
            "sourced in this terminal."
        )
        sys.exit(1)

    print("[enroll] using service {0}".format(svc))
    print("[enroll] capturing {0} frames for {1!r} -- "
          "look at the camera and stay still".format(args.frames, cleaned))

    enroll = rospy.ServiceProxy(svc, EnrollFace)
    try:
        result = enroll(name=cleaned, num_frames=args.frames)
    except rospy.ServiceException as e:
        print("ERROR: service call failed:", e)
        sys.exit(1)

    if result.success:
        print(
            "[enroll] SUCCESS: saved {0} encodings".format(
                result.saved_encodings,
            )
        )
        print("[enroll]", result.message)
    else:
        print("[enroll] FAILED:", result.message)
        sys.exit(1)


if __name__ == "__main__":
    main()
