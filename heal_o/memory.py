"""
memory.py
Heal-O persistent note memory (Phase 5f).

Stores user-supplied facts as a simple JSON list. The REMEMBER intent
writes to it; the QUESTION intent includes all facts in the LLM
system prompt so recall feels natural ("what am I allergic to?").

Storage shape:
{
  "facts": [
    {"text": "I am allergic to penicillin", "added_at": "2026-05-19T11:20:00"},
    ...
  ]
}

Gitignored: contains personal info. Copy or back up out-of-tree.
"""

import json
import os
from datetime import datetime
from typing import List


_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOTES_PATH = os.path.join(_PROJECT_ROOT, "notes.json")


def _load() -> list:
    if not os.path.isfile(NOTES_PATH):
        return []
    try:
        with open(NOTES_PATH) as f:
            data = json.load(f)
        return data.get("facts", []) if isinstance(data, dict) else []
    except Exception as e:
        print(f"[memory] Failed to load {NOTES_PATH}: {e}")
        return []


def _save(facts: list):
    try:
        with open(NOTES_PATH, "w") as f:
            json.dump({"facts": facts}, f, indent=2)
    except Exception as e:
        print(f"[memory] Failed to save: {e}")


def remember(text: str) -> bool:
    """Append a fact. Returns True on success."""
    if not text or not text.strip():
        return False
    facts = _load()
    facts.append({
        "text": text.strip(),
        "added_at": datetime.now().isoformat(timespec="seconds"),
    })
    _save(facts)
    print(f"[memory] saved: {text.strip()!r}")
    return True


def recall_all() -> List[str]:
    """Return all remembered facts as plain text strings."""
    return [f["text"] for f in _load() if f.get("text")]


def forget_matching(query: str) -> int:
    """Remove facts whose text contains `query` (case-insensitive).
    Returns the count of deleted facts."""
    if not query:
        return 0
    q = query.lower().strip()
    facts = _load()
    kept = [f for f in facts if q not in f.get("text", "").lower()]
    removed = len(facts) - len(kept)
    if removed:
        _save(kept)
    return removed
