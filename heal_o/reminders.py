"""
reminders.py
Heal-O one-time reminders (Phase 5g).

Distinct from medicines (which are recurring daily schedules) and from
notes (free-form facts). A one-time reminder fires once at its scheduled
datetime, then moves to the 'fired' list.

Storage at reminders.json (gitignored):
{
  "pending": [
    {
      "id":         "auto",                  # short unique id
      "text":       "call mom",
      "fire_at":    "2026-05-19T17:00:00",
      "created_at": "2026-05-19T10:50:00"
    }
  ],
  "fired": [
    { ... same fields plus fired_at }
  ]
}

Phase 5g design choice: one-time reminders ALWAYS speak when due,
regardless of camera presence (alarm semantics). The dialog asking
"did you do it" is NOT used here -- it's a one-shot announcement.
"""

import json
import os
import secrets
from datetime import datetime
from typing import List, Optional


_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REMINDERS_PATH = os.path.join(_PROJECT_ROOT, "reminders.json")


def _load() -> dict:
    if not os.path.isfile(REMINDERS_PATH):
        return {"pending": [], "fired": []}
    try:
        with open(REMINDERS_PATH) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"pending": [], "fired": []}
        data.setdefault("pending", [])
        data.setdefault("fired", [])
        return data
    except Exception as e:
        print(f"[reminders] failed to load {REMINDERS_PATH}: {e}")
        return {"pending": [], "fired": []}


def _save(data: dict):
    try:
        with open(REMINDERS_PATH, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[reminders] failed to save: {e}")


def _new_id() -> str:
    return secrets.token_hex(4)


def add(text: str, fire_at: datetime) -> Optional[dict]:
    """Add a new one-time reminder. Returns the stored dict on success."""
    if not text or fire_at is None:
        return None
    data = _load()
    entry = {
        "id": _new_id(),
        "text": text.strip(),
        "fire_at": fire_at.isoformat(timespec="seconds"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    data["pending"].append(entry)
    _save(data)
    print(f"[reminders] added: {entry}")
    return entry


def list_pending() -> List[dict]:
    return _load()["pending"]


def due_now(now=None) -> List[dict]:
    """Return any pending reminders whose fire_at is in the past or now."""
    now = now or datetime.now()
    out = []
    for r in _load()["pending"]:
        try:
            fa = datetime.fromisoformat(r["fire_at"])
        except Exception:
            continue
        if fa <= now:
            out.append(r)
    return out


def mark_fired(reminder_id: str) -> bool:
    """Move a pending reminder to the fired list."""
    data = _load()
    keep = []
    moved = False
    for r in data["pending"]:
        if r.get("id") == reminder_id:
            r["fired_at"] = datetime.now().isoformat(timespec="seconds")
            data["fired"].append(r)
            moved = True
        else:
            keep.append(r)
    if moved:
        data["pending"] = keep
        _save(data)
    return moved


def cancel_matching(query: str) -> int:
    """Remove pending reminders whose text contains the query
    (case-insensitive). Returns count removed. Used by FORGET later."""
    if not query:
        return 0
    q = query.lower().strip()
    data = _load()
    keep = [r for r in data["pending"] if q not in r.get("text", "").lower()]
    removed = len(data["pending"]) - len(keep)
    if removed:
        data["pending"] = keep
        _save(data)
    return removed
