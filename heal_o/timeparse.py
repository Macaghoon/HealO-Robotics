"""
timeparse.py
Heal-O time + intent extraction for scheduling commands (Phase 5g).

Why LLM-based instead of regex: Vosk often mistranscribes numbers
("eleven" -> "lemon", "eight" -> "ate"), so a regex on the transcript
fails on common phrasings. The LLM treats the full sentence as context,
which makes it robust to those slips. Time wins ambiguity per rule (b):
the NEXT future occurrence is preferred when AM/PM is unspecified.

Public API:
  extract_schedule(command_text) ->
      {
        "action":    "<brief action description>",
        "fire_at":   datetime,
        "ampm_was_specified": bool,
        "frequency": "daily" | "once" | "unknown",
      }
      or None on extraction failure.
"""

import json
import re
from datetime import datetime, timedelta
from typing import Optional

from heal_o import llm


_SYSTEM = (
    "You extract scheduling information from a user's spoken command. "
    "The transcription comes from speech-to-text and MAY have errors "
    "(e.g. numbers misheard as ordinary words). Use context. "
    "Output ONLY a single JSON object with these exact fields:\n"
    "  action     (string) brief description, e.g. 'call mom'\n"
    "  hour       (int, 1-12 if AM/PM ambiguous, 0-23 if user was explicit)\n"
    "  minute     (int, 0-59, default 0)\n"
    "  ampm       'am' or 'pm' or 'ambiguous'\n"
    "  frequency  'daily' or 'once' or 'unknown'\n"
    "No prose, no markdown fences -- just the JSON."
)


def _strip_codefence(text):
    """Remove ```json ... ``` if the LLM added it."""
    t = text.strip()
    if t.startswith("```"):
        # Cut off the first line (```json) and a trailing ``` if present
        t = "\n".join(t.split("\n")[1:])
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _resolve_to_datetime(hour, minute, ampm, now=None):
    """Apply rule (b): next future occurrence wins ambiguity."""
    now = now or datetime.now()
    candidates = []

    if ampm == "am":
        candidates.append(now.replace(hour=hour % 12, minute=minute,
                                      second=0, microsecond=0))
    elif ampm == "pm":
        h12 = hour % 12
        candidates.append(now.replace(hour=h12 + 12, minute=minute,
                                      second=0, microsecond=0))
    elif ampm == "ambiguous":
        # Both interpretations -- pick the earlier future one.
        h_base = hour % 12
        for h in (h_base, h_base + 12):
            candidates.append(now.replace(hour=h, minute=minute,
                                          second=0, microsecond=0))
    else:
        # Explicit 24h (e.g. user said "twenty thirty")
        if 0 <= hour <= 23:
            candidates.append(now.replace(hour=hour, minute=minute,
                                          second=0, microsecond=0))

    # Push any past candidate to tomorrow so we always pick the future.
    future = []
    for c in candidates:
        if c <= now:
            c = c + timedelta(days=1)
        future.append(c)
    return min(future) if future else None


def extract_schedule(command_text) -> Optional[dict]:
    """LLM-extract scheduling info from a user's spoken command.

    Returns a dict or None on failure. The dict has:
      action, fire_at (datetime), ampm_was_specified (bool), frequency (str)
    """
    if not command_text or not llm.is_available():
        return None

    prompt = f"User command: \"{command_text}\""
    reply = llm.generate(prompt, system=_SYSTEM, temperature=0.0,
                         max_tokens=150)
    if not reply:
        return None

    raw = _strip_codefence(reply)
    try:
        data = json.loads(raw)
    except Exception:
        # LLMs sometimes wrap with extra text -- find the first {...}.
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            print(f"[timeparse] could not parse LLM reply: {raw!r}")
            return None
        try:
            data = json.loads(m.group(0))
        except Exception as e:
            print(f"[timeparse] JSON parse failed: {e}; raw={raw!r}")
            return None

    if not isinstance(data, dict):
        return None

    action = (data.get("action") or "").strip()
    if not action:
        return None

    try:
        hour = int(data.get("hour"))
        minute = int(data.get("minute", 0))
    except (TypeError, ValueError):
        return None

    ampm = (data.get("ampm") or "ambiguous").lower().strip()
    if ampm not in ("am", "pm", "ambiguous"):
        ampm = "ambiguous"

    frequency = (data.get("frequency") or "unknown").lower().strip()
    if frequency not in ("daily", "once", "unknown"):
        frequency = "unknown"

    fire_at = _resolve_to_datetime(hour, minute, ampm)
    if fire_at is None:
        return None

    return {
        "action": action,
        "fire_at": fire_at,
        "ampm_was_specified": ampm in ("am", "pm"),
        "frequency": frequency,
        "hour_12": ((hour % 12) or 12),  # for read-back "11 AM" not "11:00"
        "minute": minute,
        "ampm": ampm,
    }


def humanize_time(dt) -> str:
    """'2026-05-19 23:00' -> '11 PM today' / '8 AM tomorrow'."""
    if dt is None:
        return ""
    now = datetime.now()
    h12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    suffix = "today"
    if dt.date() == (now.date() + timedelta(days=1)):
        suffix = "tomorrow"
    elif dt.date() != now.date():
        suffix = dt.strftime("on %A")
    minute = f":{dt.minute:02d}" if dt.minute else ""
    return f"{h12}{minute} {ampm} {suffix}"


if __name__ == "__main__":
    import sys
    cmd = " ".join(sys.argv[1:]) or "remind me to call mom at eleven"
    print(f"Command: {cmd}")
    result = extract_schedule(cmd)
    if result:
        print(f"  action:    {result['action']}")
        print(f"  fire_at:   {result['fire_at']}  ({humanize_time(result['fire_at'])})")
        print(f"  frequency: {result['frequency']}")
        print(f"  ampm:      {result['ampm']} (specified: {result['ampm_was_specified']})")
    else:
        print("  extraction failed")
