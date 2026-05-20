"""
live_burn.py
Live burn detection: opens the camera, runs the classifier on each frame,
draws the prediction as an overlay, and speaks the result when the
prediction has been stable + confident for several consecutive frames.

Replaces the old capture-once flow. Falls back gracefully when there is
no display (e.g. plain SSH) or no camera.
"""

import contextlib
import os
import sys
import time
from collections import deque

try:
    import cv2
    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

from heal_o.camera import (
    _open_robot_camera,
    _device_name,
    _warn_if_wrong_camera,
    ROBOT_CAMERA_INDEX,
)
from heal_o import burn_classifier, conversation
from heal_o.burn_responses import respond, _SCRIPTS, _LOW_CONFIDENCE_SCRIPT, LOW_CONFIDENCE


# --- Tuning knobs ---------------------------------------------------------
INFER_EVERY_N_FRAMES = 3        # classify every Nth display frame (saves CPU)
STABILITY_WINDOW = 6            # how many recent inferences to look at
STABILITY_MIN_CONFIDENCE = 0.65 # all window entries must be at least this
MAX_RUNTIME_SEC = 30            # safety cap: stop the loop after this long
LOCK_DISPLAY_SEC = 1.2          # hold the final overlay this long before closing
# --------------------------------------------------------------------------


def _has_display():
    """True if a graphical display is reachable for cv2.imshow."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@contextlib.contextmanager
def _silence_libjpeg():
    """
    Redirect file descriptor 2 to /dev/null for the duration of the block.

    Why: libjpeg-turbo writes "Corrupt JPEG data: N extraneous bytes ..."
    messages directly to fd 2 when decoding MJPG frames from USB webcams
    on shared hubs (e.g. the C270 on this rig). The frames decode fine --
    the warnings are cosmetic, but they spam the console during a demo.

    Trade-off: this also hides any real fd-2 errors that happen inside
    the block. Acceptable for a demo loop; set HEAL_O_KEEP_STDERR=1 to
    bypass for debugging.
    """
    if os.environ.get("HEAL_O_KEEP_STDERR") == "1":
        yield
        return
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def _color_for(label):
    """BGR colors per class (red = serious, green = OK)."""
    return {
        "degree_1": (0, 220, 220),   # yellow
        "degree_2": (0, 140, 240),   # orange
        "degree_3": (0, 0, 230),     # red
        "no_burn":  (0, 200, 0),     # green
    }.get(label, (200, 200, 200))


def _draw_overlay(frame, label, confidence, probs, stable_count):
    """Draw the classifier readout on top of the live frame."""
    h, w = frame.shape[:2]
    color = _color_for(label)

    # Top banner: top class + confidence
    cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"{label}  {confidence*100:.0f}%",
                (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    cv2.putText(frame, f"stable {stable_count}/{STABILITY_WINDOW}",
                (w - 230, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (180, 180, 180), 2)

    # Bottom: per-class probability bars
    bar_area_h = 90
    cv2.rectangle(frame, (0, h - bar_area_h), (w, h), (0, 0, 0), -1)
    for i, (cls, p) in enumerate(probs.items()):
        row_y = h - bar_area_h + 12 + i * 18
        cv2.putText(frame, f"{cls:9s} {p*100:5.1f}%",
                    (10, row_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        bar_x = 180
        cv2.rectangle(frame, (bar_x, row_y),
                      (bar_x + int(p * (w - bar_x - 20)), row_y + 12),
                      _color_for(cls), -1)

    cv2.putText(frame, "press q to quit",
                (15, h - bar_area_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def _classify_with_fallback(frame, last):
    """Classify a frame; if the classifier is unavailable, reuse last result."""
    result = burn_classifier.classify_frame(frame)
    return result if result is not None else last


def run_live_burn_check(camera_index=None, speak_fn=None):
    """
    Open a live window, run classification, speak when stable & confident.

    Returns:
        (label, confidence) -- the spoken result, or (None, 0.0) if aborted.
    """
    if not _CV2_AVAILABLE:
        print("[live] OpenCV not installed.")
        return None, 0.0
    if not _has_display():
        print("[live] No DISPLAY available -- skipping live window.")
        return None, 0.0

    idx = camera_index if camera_index is not None else ROBOT_CAMERA_INDEX
    # Retry the open a couple of times -- the V4L2 device can be briefly
    # locked while another component (e.g. the ambient thread) hands off
    # the camera handle, and a single open attempt sometimes loses the race.
    cap = None
    for attempt in range(4):
        cap = _open_robot_camera(idx)
        if cap is not None and cap.isOpened():
            break
        if cap is not None:
            cap.release()  # don't leak the V4L2 fd on a failed open
            cap = None
        time.sleep(0.4)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        print(f"[live] Could not open camera at index {idx} after retries.")
        return None, 0.0
    _warn_if_wrong_camera(idx)
    print(f"[live] Live burn check on /dev/video{idx} "
          f"({_device_name(idx) or 'unknown'}). Press q to quit.")

    history = deque(maxlen=STABILITY_WINDOW)
    last = {
        "label": "...",
        "confidence": 0.0,
        "probabilities": {l: 0.0 for l in burn_classifier.LABELS},
    }
    spoken = (None, 0.0)
    frame_count = 0
    start = time.time()

    try:
        with _silence_libjpeg():
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[live] Camera read failed.")
                    break

                if frame_count % INFER_EVERY_N_FRAMES == 0:
                    last = _classify_with_fallback(frame, last)
                    history.append((last["label"], last["confidence"]))

                stable_count = sum(1 for l, _ in history if l == last["label"])
                _draw_overlay(frame, last["label"], last["confidence"],
                              last["probabilities"], stable_count)

                cv2.imshow("Heal-O: live burn check", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("[live] Quit by user.")
                    break

                is_stable = (
                    len(history) == STABILITY_WINDOW
                    and all(l == last["label"] for l, _ in history)
                    and all(c >= STABILITY_MIN_CONFIDENCE for _, c in history)
                )
                if is_stable:
                    print(f"[live] Locked: {last['label']} "
                          f"({last['confidence']*100:.1f}%)")
                    spoken = (last["label"], last["confidence"])
                    _hold(cap, last, LOCK_DISPLAY_SEC)
                    break

                if time.time() - start > MAX_RUNTIME_SEC:
                    print(f"[live] {MAX_RUNTIME_SEC}s timeout -- "
                          f"using best-so-far ({last['label']}).")
                    spoken = (last["label"], last["confidence"])
                    break

                frame_count += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    label, conf = spoken
    if label is not None and speak_fn is not None:
        # Speak the (possibly LLM-rephrased) initial result.
        spoken_text = respond(label, conf, use_llm=True)
        speak_fn(spoken_text)

        # Hand off to the follow-up conversation. Pass the STATIC script
        # as `base_script` so the LLM dialog sees the canonical safety
        # wording, not the (possibly varied) rephrased one.
        if conf >= LOW_CONFIDENCE:
            base_script = _SCRIPTS.get(label, _LOW_CONFIDENCE_SCRIPT)
        else:
            base_script = _LOW_CONFIDENCE_SCRIPT
        conversation.run_followup(label, conf, base_script, speak_fn)
    return spoken


def _hold(cap, last, seconds):
    """Show the final overlay for a moment before closing the window."""
    start = time.time()
    while time.time() - start < seconds:
        ok, fr = cap.read()
        if not ok:
            break
        _draw_overlay(fr, last["label"], last["confidence"],
                      last["probabilities"], STABILITY_WINDOW)
        cv2.imshow("Heal-O: live burn check", fr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


if __name__ == "__main__":
    label, conf = run_live_burn_check()
    print(f"Final: {label} ({conf*100:.1f}%)")
