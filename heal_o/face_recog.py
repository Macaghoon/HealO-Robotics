"""
face_recog.py
Heal-O face identification (Phase 5b).

Wraps the `face_recognition` library (dlib-based) to give us a small
project-shaped API:
  - encode_face(bgr_frame)         -> 128-d encoding or None
  - enroll_user(name, encodings)   -> saves to enrolled_users/<name>.npy
  - load_enrolled()                -> dict {name: ndarray of encodings}
  - identify_full(bgr_frame)       -> 'no_face' / 'stranger' / <name>

Demo-safe: if face_recognition isn't installed or there are no enrolled
users yet, identify_full() returns 'no_face' / 'stranger' appropriately
and the ambient loop falls back to Phase 5a behaviour (any face counts).
Biometric data lives in enrolled_users/ -- already gitignored.
"""

import os
from typing import Optional

import numpy as np

try:
    import face_recognition
    _FR_AVAILABLE = True
except Exception:
    _FR_AVAILABLE = False

try:
    import cv2
    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False


_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENROLLED_DIR = os.path.join(_PROJECT_ROOT, "enrolled_users")

# Lower distance = stricter. face_recognition's library default is 0.6;
# 0.55 reduces false-positive matches against strangers a bit, at the
# cost of occasionally not recognising the enrolled user from a bad
# angle. Tunable by callers.
DEFAULT_TOLERANCE = 0.55


def is_available():
    return _FR_AVAILABLE and _CV2_AVAILABLE


def _bgr_to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_face(bgr_frame, model="hog"):
    """
    Compute a 128-d face encoding from a BGR frame.

    Returns the encoding (numpy array) when EXACTLY ONE face is found
    -- ambiguous multi-face frames return None so enrolment can't
    accidentally mix two people. `model='hog'` is the CPU-friendly path
    (uses dlib's HoG detector). 'cnn' is more accurate but needs a GPU.
    """
    if not is_available() or bgr_frame is None:
        return None
    rgb = _bgr_to_rgb(bgr_frame)
    locations = face_recognition.face_locations(rgb, model=model)
    if len(locations) != 1:
        return None
    encodings = face_recognition.face_encodings(
        rgb, known_face_locations=locations
    )
    return encodings[0] if encodings else None


def enroll_user(name, encodings):
    """Save a user's stack of face encodings to enrolled_users/<name>.npy."""
    os.makedirs(ENROLLED_DIR, exist_ok=True)
    arr = np.asarray(encodings, dtype=np.float64)
    path = os.path.join(ENROLLED_DIR, f"{name}.npy")
    np.save(path, arr)
    print(f"[face] Enrolled '{name}' with {len(arr)} encodings -> {path}")
    return path


def load_enrolled():
    """Return {name: ndarray of encodings} for every .npy in ENROLLED_DIR."""
    enrolled = {}
    if not os.path.isdir(ENROLLED_DIR):
        return enrolled
    for fn in os.listdir(ENROLLED_DIR):
        if not fn.endswith(".npy"):
            continue
        name = fn[:-4]
        try:
            enrolled[name] = np.load(os.path.join(ENROLLED_DIR, fn))
        except Exception as e:
            print(f"[face] Failed to load {fn}: {e}")
    return enrolled


def identify_full(bgr_frame, tolerance=DEFAULT_TOLERANCE) -> str:
    """
    Returns one of:
        'no_face'  -- no face detected in the frame
        'stranger' -- face detected but distance >= tolerance for all enrolled
        <name>     -- best-matched enrolled user
    """
    if not is_available():
        return "no_face"
    enc = encode_face(bgr_frame)
    if enc is None:
        return "no_face"
    enrolled = load_enrolled()
    if not enrolled:
        return "stranger"   # face exists, nobody enrolled

    best_name = None
    best_dist = float("inf")
    for name, known_encs in enrolled.items():
        if known_encs.size == 0:
            continue
        dists = face_recognition.face_distance(known_encs, enc)
        min_dist = float(np.min(dists))
        if min_dist < best_dist:
            best_dist = min_dist
            best_name = name

    return best_name if best_dist < tolerance else "stranger"
