"""
enroll_face.py
Enroll a user's face for Phase 5b person identification.

Run from the project root:
    python scripts/enroll_face.py NAME

Opens the robot camera, captures 5 photos (different angles + expression),
computes face encodings, and saves them to enrolled_users/NAME.npy.

Tips for good enrolment:
- Even lighting on your face, no strong backlight
- Be the only face in frame for each capture (multi-face frames are
  skipped to avoid accidentally encoding the wrong person)
- The prompts ask you to slightly change angle/expression -- that's
  what makes recognition robust later

Press q during any countdown to abort.
"""

import os
import sys
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2

from heal_o.camera import _open_robot_camera, ROBOT_CAMERA_INDEX
from heal_o import face_recog


N_CAPTURES = 5
COUNTDOWN_SEC = 3
WINDOW_TITLE = "Heal-O face enrollment"

POSE_PROMPTS = [
    "Look STRAIGHT at the camera.",
    "Turn your head slightly to the LEFT.",
    "Turn your head slightly to the RIGHT.",
    "SMILE.",
    "Neutral face again.",
]


def _draw_text(frame, text, y=40, color=(0, 255, 0), scale=1.0, thick=2):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick)


def _countdown(cap, prompt, seconds):
    """Show the prompt + a live countdown for `seconds` seconds.
    Returns True if completed, False if user pressed q to abort."""
    start = time.time()
    while time.time() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            continue
        remaining = max(1, int(seconds - (time.time() - start)) + 1)
        disp = frame.copy()
        _draw_text(disp, prompt, y=40, color=(0, 200, 255), scale=0.8)
        _draw_text(disp, f"Capturing in {remaining}", y=80,
                   color=(0, 220, 0), scale=1.2, thick=3)
        cv2.imshow(WINDOW_TITLE, disp)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            return False
    return True


def _capture_one(cap, max_attempts=15):
    """Grab frames until we get a clean single-face encoding. None on giveup."""
    for _ in range(max_attempts):
        ok, frame = cap.read()
        if not ok:
            continue
        enc = face_recog.encode_face(frame)
        if enc is not None:
            # Brief 'CAPTURED!' flash for feedback
            disp = frame.copy()
            _draw_text(disp, "CAPTURED!", y=50, color=(0, 230, 0),
                       scale=1.4, thick=3)
            cv2.imshow(WINDOW_TITLE, disp)
            cv2.waitKey(700)
            return enc
        time.sleep(0.1)
    return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/enroll_face.py <name>")
        print("Example: python scripts/enroll_face.py mustar")
        sys.exit(1)

    name = sys.argv[1].strip().lower()
    if not name:
        print("Name cannot be empty.")
        sys.exit(1)

    if not face_recog.is_available():
        print("[enroll] face_recognition library not installed.")
        print("[enroll] Run: pip install face_recognition")
        sys.exit(1)

    print(f"[enroll] Enrolling face for '{name}'")
    print(f"[enroll] Opening camera at index {ROBOT_CAMERA_INDEX}...")
    cap = _open_robot_camera(ROBOT_CAMERA_INDEX)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        print("[enroll] Could not open the camera.")
        sys.exit(1)

    cv2.namedWindow(WINDOW_TITLE)
    encodings = []
    try:
        for i in range(N_CAPTURES):
            prompt = POSE_PROMPTS[i] if i < len(POSE_PROMPTS) else \
                "Look at the camera."
            print(f"\n[enroll] {i+1}/{N_CAPTURES}: {prompt}")
            if not _countdown(cap, prompt, COUNTDOWN_SEC):
                print("[enroll] Cancelled.")
                return
            enc = _capture_one(cap)
            if enc is None:
                print("[enroll] No single clear face detected; skipping.")
                continue
            encodings.append(enc)
            print(f"[enroll] Got encoding {len(encodings)}.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not encodings:
        print("[enroll] No usable encodings captured. Try again with better "
              "lighting and only one face in frame.")
        sys.exit(1)

    face_recog.enroll_user(name, encodings)
    print(f"\n[enroll] Done. Saved {len(encodings)} encodings for '{name}'.")
    print(f"[enroll] Now run: python -m heal_o.robot")


if __name__ == "__main__":
    main()
