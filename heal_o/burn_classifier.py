"""
burn_classifier.py
Heal-O burn classifier (Week 4).

Loads the fine-tuned MobileNetV2 TFLite model from Robotic_models/ and
predicts one of: degree_1, degree_2, degree_3, no_burn.

Demo-safe (section 9): if the model file or the TFLite runtime is missing,
classify() returns None instead of crashing -- main.py then speaks a
cautious fallback message.

Runtime: tries tflite-runtime first (lightweight, robot-friendly); falls
back to tensorflow.lite if only full TF is installed. So the dev laptop
with `tensorflow` and the robot with `tflite-runtime` run the same code.
"""

import os

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except Exception:
    _NUMPY_AVAILABLE = False

try:
    import cv2
    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

# Try runtimes in this order:
#   1. ai-edge-litert    -- Google's newer TFLite package (post-2024 rebrand).
#                          Required for models exported with TF >=2.17 because
#                          older `tflite-runtime` (max version 2.14.0) doesn't
#                          know newer opcodes like FULLY_CONNECTED v12.
#   2. tflite-runtime    -- legacy lightweight runtime, fine for older models.
#   3. tensorflow.lite   -- full TF as a heavy fallback.
_Interpreter = None
_RUNTIME = None
try:
    from ai_edge_litert.interpreter import Interpreter as _Interpreter
    _RUNTIME = "ai-edge-litert"
except Exception:
    try:
        from tflite_runtime.interpreter import Interpreter as _Interpreter
        _RUNTIME = "tflite-runtime"
    except Exception:
        try:
            import tensorflow as _tf
            _Interpreter = _tf.lite.Interpreter
            _RUNTIME = f"tensorflow.lite (TF {_tf.__version__})"
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Class label order.
#
# Best guess: Keras image_dataset_from_directory() assigns indices
# alphabetically by folder name. If a calibration test shows a different
# order (run: python3 scripts/calibrate_classifier.py path/to/known_image),
# JUST REORDER THIS LIST -- nothing else in the project needs to change.
# ---------------------------------------------------------------------------
LABELS = ["degree_1", "degree_2", "degree_3", "no_burn"]

INPUT_SIZE = 224  # MobileNetV2 1.00 224

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(
    _PROJECT_ROOT, "Robotic_models", "tflite", "mobilenetv2_ft.tflite"
)

_interpreter = None  # lazy-loaded once


def _load():
    """Load the TFLite interpreter once and cache it. Returns None on failure."""
    global _interpreter
    if _interpreter is not None:
        return _interpreter
    if _Interpreter is None:
        print("[classifier] No TFLite runtime found. Install one with:")
        print("  pip3 install tflite-runtime    (recommended for the robot)")
        print("  pip3 install tensorflow        (heavier fallback)")
        return None
    if not _NUMPY_AVAILABLE:
        print("[classifier] numpy not installed. Run: pip3 install numpy")
        return None
    if not os.path.isfile(MODEL_PATH):
        print(f"[classifier] Model file not found: {MODEL_PATH}")
        return None
    _interpreter = _Interpreter(model_path=MODEL_PATH)
    _interpreter.allocate_tensors()
    print(f"[classifier] Loaded {MODEL_PATH} via {_RUNTIME}")
    return _interpreter


def _preprocess_array(bgr_frame):
    """BGR numpy frame -> (1,224,224,3) float32 in [-1,1] for MobileNetV2."""
    img = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img = img.astype(np.float32)
    img = (img / 127.5) - 1.0
    return np.expand_dims(img, axis=0)


def _preprocess(image_path):
    """File path -> preprocessed array, or None on failure."""
    if not _CV2_AVAILABLE:
        print("[classifier] OpenCV not installed. Run: pip3 install opencv-python")
        return None
    img = cv2.imread(image_path)
    if img is None:
        print(f"[classifier] Could not read image: {image_path}")
        return None
    return _preprocess_array(img)


def _run(x):
    """Run inference on a prepared input array. Returns dict or None."""
    interpreter = _load()
    if interpreter is None or x is None:
        return None
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_details["index"], x)
    interpreter.invoke()
    probs = interpreter.get_tensor(output_details["index"])[0]
    top_idx = int(np.argmax(probs))
    return {
        "label": LABELS[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {LABELS[i]: float(p) for i, p in enumerate(probs)},
    }


def classify(image_path):
    """Classify one image file. Returns {label, confidence, probabilities} or None."""
    return _run(_preprocess(image_path))


def classify_frame(bgr_frame):
    """Classify one camera frame (BGR numpy array). Same return shape as classify()."""
    if not _CV2_AVAILABLE or bgr_frame is None:
        return None
    return _run(_preprocess_array(bgr_frame))


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 -m heal_o.burn_classifier <image_path>")
        sys.exit(1)
    result = classify(sys.argv[1])
    if result is None:
        print("Classification failed.")
        sys.exit(1)
    print(f"Top: {result['label']}  ({result['confidence']*100:.1f}%)")
    for label, p in result["probabilities"].items():
        print(f"  {label:12s} {p*100:5.1f}%")
