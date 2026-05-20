"""
meds.py
Heal-O scheduled medicine reminders (Phase 5e).

Reads a per-user medicine schedule from meds.json at the project root.
Each medicine has a name, times-of-day, optional minimum spacing between
doses, and optional notes. Daily "taken" state lives in memory and
resets when the local date changes.

JSON shape:
{
  "<user_name>": [
    {
      "name": "Vitamin D",
      "times": ["08:00", "20:00"],
      "min_spacing_hours": 8,
      "notes": "Take with food"
    },
    ...
  ]
}

A medicine is "due" when:
  - the current time is between any scheduled time and 30 minutes after it,
  - AND that dose hasn't been marked taken yet,
  - AND the previous dose (if any) is at least min_spacing_hours ago,
  - AND we haven't reminded for it in the last ~60 seconds (debounce),
  - AND any active snooze has expired.
"""

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MEDS_CONFIG = os.path.join(_PROJECT_ROOT, "meds.json")

# How many minutes after a scheduled time the med is still "due"
WINDOW_MINUTES = 30
# How long after a reminder before we re-trigger if user gave no answer
REMINDER_DEBOUNCE_SEC = 60


@dataclass
class Medicine:
    name: str
    times: List[str]           # "HH:MM" 24h strings
    min_spacing_hours: float = 0.0
    notes: str = ""
    # Phase 5f: a med can be deactivated by voice ("stop reminding me about X")
    # without removing the row, so re-enabling later restores the schedule.
    enabled: bool = True

    # Daily state -- reset at midnight by Schedule
    taken_today: List[datetime] = field(default_factory=list)
    last_reminded: Optional[float] = None
    snooze_until: Optional[float] = None

    def is_due_now(self, now=None) -> bool:
        if not self.enabled:
            return False
        now = now or datetime.now()

        if self.snooze_until and time.time() < self.snooze_until:
            return False
        if (self.last_reminded
                and time.time() - self.last_reminded < REMINDER_DEBOUNCE_SEC):
            return False

        for t_str in self.times:
            try:
                hh, mm = (int(x) for x in t_str.split(":"))
            except Exception:
                continue
            sched = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if not (sched <= now <= sched + timedelta(minutes=WINDOW_MINUTES)):
                continue
            # In window. Already taken in this window?
            if any(t >= sched for t in self.taken_today):
                continue
            # Respect min spacing
            if self.taken_today and self.min_spacing_hours > 0:
                last = max(self.taken_today)
                gap_hours = (now - last).total_seconds() / 3600.0
                if gap_hours < self.min_spacing_hours:
                    continue
            return True
        return False

    def mark_taken(self):
        self.taken_today.append(datetime.now())
        self.snooze_until = None
        self.last_reminded = None

    def mark_reminded(self):
        self.last_reminded = time.time()

    def snooze(self, seconds):
        self.snooze_until = time.time() + seconds
        # Clearing last_reminded so the debounce doesn't double-suppress
        self.last_reminded = None


class Schedule:
    """Holds the per-user list of Medicine objects. Reloads from disk
    if the file has been modified, and resets daily state at midnight."""

    def __init__(self):
        self._users: dict = {}      # name -> List[Medicine]
        self._loaded_mtime: float = 0.0
        self._loaded_date = None

    def _maybe_reload(self):
        # Reload if the file is newer than the last load
        try:
            mtime = os.path.getmtime(MEDS_CONFIG) if \
                os.path.isfile(MEDS_CONFIG) else 0.0
        except OSError:
            mtime = 0.0

        today = datetime.now().date()
        if (mtime != self._loaded_mtime) or (today != self._loaded_date):
            self._load_from_disk()
            self._loaded_mtime = mtime
            self._loaded_date = today

    def _load_from_disk(self):
        if not os.path.isfile(MEDS_CONFIG):
            self._users = {}
            return
        try:
            with open(MEDS_CONFIG) as f:
                raw = json.load(f)
        except Exception as e:
            print(f"[meds] Failed to load {MEDS_CONFIG}: {e}")
            self._users = {}
            return

        # Preserve daily 'taken' history across reloads only when the
        # date hasn't changed (so editing the file doesn't lose state).
        prev = self._users
        new_users = {}
        same_day = (self._loaded_date == datetime.now().date())
        for raw_user, raw_meds in raw.items():
            if raw_user.startswith("_"):
                continue  # skip comment/meta keys
            user_key = raw_user.lower()
            new_users[user_key] = []
            for m in raw_meds:
                if not isinstance(m, dict):
                    continue
                med = Medicine(
                    name=m.get("name", "your medicine"),
                    times=list(m.get("times", [])),
                    min_spacing_hours=float(m.get("min_spacing_hours", 0)),
                    notes=str(m.get("notes", "")),
                    enabled=bool(m.get("enabled", True)),
                )
                # Restore daily state if same med name & same day
                if same_day:
                    old = next(
                        (o for o in prev.get(user_key, [])
                         if o.name == med.name),
                        None,
                    )
                    if old:
                        med.taken_today = list(old.taken_today)
                        med.snooze_until = old.snooze_until
                new_users[user_key].append(med)
        self._users = new_users
        if self._users:
            print(f"[meds] schedule loaded: users={sorted(self._users.keys())}")

    def _save_to_disk(self):
        """Persist current Medicine state (enabled flag, etc.) back to JSON."""
        data = {}
        for user, meds_list in self._users.items():
            data[user] = []
            for m in meds_list:
                entry = {
                    "name": m.name,
                    "times": m.times,
                    "min_spacing_hours": m.min_spacing_hours,
                    "notes": m.notes,
                }
                if not m.enabled:
                    entry["enabled"] = False
                data[user].append(entry)
        try:
            with open(MEDS_CONFIG, "w") as f:
                json.dump(data, f, indent=2)
            self._loaded_mtime = os.path.getmtime(MEDS_CONFIG)
        except Exception as e:
            print(f"[meds] Failed to save: {e}")

    def disable_medicine(self, user_name, med_name) -> Optional[Medicine]:
        """Mark a med as inactive AND persist to disk. Returns the Medicine
        if found, None otherwise. Used by the FORGET intent."""
        self._maybe_reload()
        med = self.find(user_name, med_name)
        if med is None:
            return None
        med.enabled = False
        self._save_to_disk()
        return med

    def enable_medicine(self, user_name, med_name) -> Optional[Medicine]:
        """Re-activate a med ('I'm taking X again')."""
        self._maybe_reload()
        med = self.find(user_name, med_name)
        if med is None:
            return None
        med.enabled = True
        self._save_to_disk()
        return med

    def list_active(self, user_name) -> List[Medicine]:
        """For LLM context: what meds is this user actually on right now?"""
        self._maybe_reload()
        return [m for m in self._users.get((user_name or "").lower(), [])
                if m.enabled]

    def due_for(self, user_name) -> List[Medicine]:
        """Return all medicines currently due for a given user (lower-cased)."""
        self._maybe_reload()
        if not user_name:
            return []
        meds = self._users.get(user_name.lower(), [])
        return [m for m in meds if m.is_due_now()]

    def find(self, user_name, med_name) -> Optional[Medicine]:
        """Look up a specific medicine; used by snooze / mark-taken hooks."""
        self._maybe_reload()
        for m in self._users.get((user_name or "").lower(), []):
            if m.name.lower() == med_name.lower():
                return m
        return None

    def has_any_users(self) -> bool:
        self._maybe_reload()
        return bool(self._users)


# Module-level singleton; ambient.py uses this directly.
SCHEDULE = Schedule()


if __name__ == "__main__":
    SCHEDULE._maybe_reload()
    print(f"Config path: {MEDS_CONFIG}")
    print(f"Exists: {os.path.isfile(MEDS_CONFIG)}")
    print(f"Users: {sorted(SCHEDULE._users.keys())}")
    now = datetime.now()
    print(f"Now: {now.isoformat(timespec='seconds')}")
    for user, meds in SCHEDULE._users.items():
        print(f"\nUser {user!r}:")
        for m in meds:
            due = m.is_due_now()
            print(f"  - {m.name:20s} times={m.times}  due_now={due}  "
                  f"taken_today={len(m.taken_today)}")
