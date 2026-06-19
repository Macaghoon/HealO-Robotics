"""
_face_worker.py
Long-running face-recognition worker.

Runs in the conda `heal_o` env (Python 3.10) where `face_recognition`
and `dlib` are installed. The ROS `vision_node` (running in system
Python 3.8 where those libraries don't load) spawns this script as a
subprocess and talks to it over a simple JSON line protocol.

Protocol:
    parent -> worker (stdin):   one JSON object per line
        {"cmd": "identify", "path": "/tmp/frame.jpg"}
        {"cmd": "enroll", "name": "farhan",
         "paths": ["/tmp/1.jpg", "/tmp/2.jpg", ...]}
        {"cmd": "reload"}                # re-read enrolled_users/
        {"cmd": "quit"}
    worker -> parent (stdout):  one JSON object per line (plus the
                                "__ready__" marker on startup)

Launch with:
    /home/mustar/miniforge3/envs/heal_o/bin/python -m heal_o._face_worker

Stdout is reserved for protocol responses. Anything the
face_recognition library prints to stdout during import / model load
is redirected to stderr so it doesn't pollute the protocol stream.
"""

import json
import os
import sys

# Force any incidental stdout writes (model load chatter) to stderr.
# Only our explicit _emit() writes reach the parent.
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np  # noqa: E402

from heal_o import face_recog  # noqa: E402


def _emit(obj):
    """Write one JSON line to the real stdout (parent pipe) and flush."""
    _REAL_STDOUT.write(json.dumps(obj) + "\n")
    _REAL_STDOUT.flush()


def _emit_marker(marker):
    _REAL_STDOUT.write(marker + "\n")
    _REAL_STDOUT.flush()


def _load_bgr(path):
    """Read a JPEG/PNG into a BGR ndarray (the format face_recog wants)."""
    try:
        import cv2  # local import so the worker doesn't pay it if unused
        return cv2.imread(path)
    except Exception as exc:
        return None


def _identify(path):
    frame = _load_bgr(path)
    if frame is None:
        return {
            "success": False,
            "state": "no_face",
            "name": "",
            "distance": -1.0,
            "message": "could not read {0}".format(path),
        }
    try:
        state = face_recog.identify_full(frame)
    except Exception as exc:
        return {
            "success": False,
            "state": "no_face",
            "name": "",
            "distance": -1.0,
            "message": "identify raised: {0}".format(exc),
        }
    # identify_full returns: 'no_face' | 'stranger' | <name>
    if state in ("no_face", "stranger"):
        return {
            "success": True,
            "state": state,
            "name": "",
            "distance": -1.0,
            "message": "ok",
        }
    return {
        "success": True,
        "state": state,
        "name": state,
        "distance": -1.0,    # not computed here; can be added later
        "message": "ok",
    }


def _enroll(name, paths):
    """Encode every frame in `paths`, stack them, save as
    enrolled_users/<name>.npy. Returns counts so the parent can verify."""
    if not name:
        return {"success": False, "saved": 0, "message": "empty name"}

    encodings = []
    errors = []
    for path in paths:
        frame = _load_bgr(path)
        if frame is None:
            errors.append("could not read {0}".format(path))
            continue
        try:
            enc = face_recog.encode_face(frame)
        except Exception as exc:
            errors.append("encode_face raised: {0}".format(exc))
            continue
        if enc is None:
            # encode_face returns None when not exactly one face is found
            errors.append("no single face in {0}".format(os.path.basename(path)))
            continue
        encodings.append(enc)

    if not encodings:
        return {
            "success": False,
            "saved": 0,
            "message": "no usable frames. " + " | ".join(errors)[:200],
        }

    try:
        face_recog.enroll_user(name, encodings)
    except Exception as exc:
        return {
            "success": False,
            "saved": 0,
            "message": "enroll_user raised: {0}".format(exc),
        }

    return {
        "success": True,
        "saved": len(encodings),
        "message": "saved {0} encodings".format(len(encodings)),
    }


def _reload():
    # face_recog.identify_full re-reads enrolled_users on every call, so
    # there's nothing to reload here. Provided for protocol symmetry.
    enrolled = face_recog.load_enrolled()
    return {
        "success": True,
        "users": sorted(enrolled.keys()),
        "message": "loaded {0} users".format(len(enrolled)),
    }


def _handle(req):
    cmd = req.get("cmd")
    if cmd == "identify":
        return _identify(req.get("path", ""))
    if cmd == "enroll":
        return _enroll(req.get("name", ""), req.get("paths", []))
    if cmd == "reload":
        return _reload()
    return {"success": False, "message": "unknown cmd: {0!r}".format(cmd)}


def main():
    # Pre-load: encoding nothing forces face_recognition's models into
    # memory so the first real identify call doesn't pay the load cost.
    try:
        _ = face_recog.is_available()
        face_recog.load_enrolled()
    except Exception:
        pass

    _emit_marker("__ready__")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _emit({
                "success": False,
                "message": "bad json: {0}".format(exc),
            })
            continue
        if req.get("cmd") == "quit":
            break
        try:
            resp = _handle(req)
        except Exception as exc:
            resp = {
                "success": False,
                "message": "worker exception: {0}".format(exc),
            }
        _emit(resp)


if __name__ == "__main__":
    main()
