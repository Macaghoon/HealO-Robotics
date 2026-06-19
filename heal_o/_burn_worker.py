"""
_burn_worker.py
Long-running burn-classifier worker.

Runs in the conda `heal_o` env (Python 3.10) where the modern
`ai-edge-litert` TFLite runtime is installed, so the MobileNetV2
model's FULLY_CONNECTED v12 opcode loads correctly. The ROS
`vision_node` (running in system Python 3.8) spawns this script as
a subprocess and feeds it image paths over stdin, then reads JSON
classification results from stdout.

Protocol:
    parent -> worker (stdin):  one absolute image path per line
                               ("__quit__" to shut down)
    worker -> parent (stdout): one JSON object per line, with keys
                               success, label, confidence,
                               probabilities, message

Launch with:
    /home/mustar/miniforge3/envs/heal_o/bin/python -m heal_o._burn_worker

The worker prints "__ready__" on stdout once the model is loaded so
the parent can wait for it before sending the first request.
"""

import json
import os
import sys

# Critical: redirect any stdout chatter from heal_o.burn_classifier
# (which prints "[classifier] Loaded ..." on first import / load) to
# stderr so it doesn't pollute the JSON protocol the parent reads on
# stdout. The redirect is in effect for the entire worker lifetime --
# only our explicit sys.__stdout__ writes reach the parent.
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

from heal_o import burn_classifier  # noqa: E402


def _emit(obj):
    """Write one JSON line to the REAL stdout (the parent pipe) and
    flush so the parent reads it promptly."""
    _REAL_STDOUT.write(json.dumps(obj) + "\n")
    _REAL_STDOUT.flush()


def _emit_marker(marker):
    _REAL_STDOUT.write(marker + "\n")
    _REAL_STDOUT.flush()


def _classify(path):
    try:
        result = burn_classifier.classify(path)
    except Exception as exc:
        return {
            "success": False,
            "label": "",
            "confidence": 0.0,
            "probabilities": {},
            "message": "classify raised: {0}".format(exc),
        }
    if result is None:
        return {
            "success": False,
            "label": "",
            "confidence": 0.0,
            "probabilities": {},
            "message": "classifier returned no result",
        }
    return {
        "success": True,
        "label": str(result.get("label", "")),
        "confidence": float(result.get("confidence", 0.0)),
        "probabilities": {
            k: float(v) for k, v in (result.get("probabilities") or {}).items()
        },
        "message": "ok",
    }


def _warm_up():
    """Force the TFLite interpreter + weights into memory now so the
    first real classify call returns fast. Uses any image we can find
    under demo_images/ to drive a full classify pass; falls back to a
    silent no-op if nothing is available (the first real call will
    then pay the load cost)."""
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
    demo_dir = os.path.join(repo_root, "demo_images")
    try:
        for name in sorted(os.listdir(demo_dir)):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                full = os.path.join(demo_dir, name)
                _ = burn_classifier.classify(full)
                return
    except Exception:
        pass


def main():
    _warm_up()
    _emit_marker("__ready__")

    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        if path == "__quit__":
            break
        _emit(_classify(path))


if __name__ == "__main__":
    main()
