"""
preview.py
"What the robot sees" window, single-GUI-thread model.

OpenCV's HighGUI is not thread-safe. Earlier we ran cv2.imshow on the
ambient thread; that collided with the burn-check window opened from
the main thread, causing X11/Qt state corruption and freezes.

Fix: ambient pushes the latest annotated frame here via push(), and
the MAIN thread (the same one that runs the burn-check window) calls
tick() periodically to render it. All cv2 GUI calls now happen on a
single thread, which HighGUI does support.

Public API:
    is_enabled()       True if preview should show (env + display checks)
    push(frame, state, face_rects)   ambient calls this with latest data
    tick()             main thread renders the latest pushed frame
    close()            main thread tears down the window cleanly
"""

import os
import threading

from heal_o import config

try:
    import cv2
    _CV2 = True
except Exception:
    _CV2 = False


WINDOW = "Heal-O: what the robot sees"

_lock = threading.Lock()
_latest = None         # (frame, state, face_rects)
_window_open = False


def is_enabled():
    """Preview should show iff: cv2 available, a display is reachable,
    and the user hasn't opted out via HEAL_O_NO_PREVIEW=1."""
    if not _CV2:
        return False
    if config.NO_PREVIEW:
        return False
    return bool(os.environ.get("DISPLAY")
                or os.environ.get("WAYLAND_DISPLAY"))


def push(frame, state, face_rects):
    """Ambient thread: latest frame + state. Cheap; just stores a ref."""
    global _latest
    if not is_enabled() or frame is None:
        return
    # Copy so the producer can reuse its buffer.
    with _lock:
        _latest = (frame.copy(), state, list(face_rects or []))


def tick():
    """Main thread: render the latest pushed frame. No-op if disabled
    or no frame has been pushed yet. Safe to call many times per second."""
    global _window_open
    if not is_enabled():
        return
    with _lock:
        data = _latest
    if data is None:
        return
    frame, state, face_rects = data
    _draw_overlay(frame, state, face_rects)
    try:
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)
        _window_open = True
    except Exception as e:
        print(f"[preview] render error: {e}")


def close():
    """Main thread: tear down the window. Call before another cv2 GUI
    user (e.g. the burn-check window) takes over."""
    global _window_open
    if not _window_open or not _CV2:
        return
    try:
        cv2.destroyAllWindows()
        # Pump enough events that X11/Qt fully discards the window state.
        for _ in range(8):
            cv2.waitKey(20)
    except Exception:
        pass
    _window_open = False


# ---- Overlay drawing -----------------------------------------------------
_PRESENCE_COLORS = {
    "no_face":  (130, 130, 130),   # gray
    "stranger": (0, 165, 255),     # orange
    "anyone":   (80, 220, 0),      # green (no enrolment fallback)
}


def _color_for(state):
    return _PRESENCE_COLORS.get(state, (80, 220, 0))   # named user -> green


def _draw_overlay(frame, state, face_rects):
    h, w = frame.shape[:2]
    color = _color_for(state)
    label = (state.upper() if state in ("no_face", "stranger", "anyone")
             else f"USER: {state.upper()}")

    cv2.rectangle(frame, (0, 0), (w, 44), (0, 0, 0), -1)
    cv2.putText(frame, label, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    for (x, y, fw, fh) in face_rects:
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)

    cv2.rectangle(frame, (0, h - 24), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, "Heal-O is watching", (10, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
