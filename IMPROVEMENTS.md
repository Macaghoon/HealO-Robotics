# Heal-O — Improvement Backlog

Audit done 2026-05-25 against the demo-ready 2026-05-20 state.

> **Reality-check note (2026-05-25):** An earlier draft of this doc
> listed three "critical" bugs sourced from a sub-agent that only read
> code excerpts. After reading the full files I confirmed all three
> were false alarms. They're documented at the bottom under
> "Invalidated audit claims" so the reasoning is visible. The genuine
> improvements below are what's actually worth doing.

## Real wins — do these

### 1. One `config.py` for hardware + tuning constants
- Today: `ROBOT_CAMERA_INDEX` lives in [heal_o/camera.py:44](heal_o/camera.py#L44),
  the Vosk model candidate list in [heal_o/audio.py:37-46](heal_o/audio.py#L37-L46),
  Piper voice in [heal_o/speech.py:24](heal_o/speech.py#L24), reminder
  intervals + face-detect cadence + factor env-var in
  [heal_o/ambient.py:40-86](heal_o/ambient.py#L40-L86), and a fistful
  of others.
- The CLAUDE.md "Tuning knobs" table is huge for a reason — they're
  scattered.
- Fix: one `heal_o/config.py` that pulls env vars once and exports
  typed constants. Existing modules re-import for backwards-compat.
- Effort: ~30 min. Biggest portability win when moving to robot hw.

### 2. Pytest harness + first tests
- Today: zero tests.
- Cheapest first targets are pure-function modules:
  1. [heal_o/timeparse.py](heal_o/timeparse.py) — time extraction +
     AM/PM rule (b) ("eleven" at 3 PM → 11 PM tonight). Fastest to
     test, regresses the most (LLM prompt drift).
  2. Intent classifier in [heal_o/robot.py](heal_o/robot.py) —
     `parse_intent()` is pure-string. Would have caught the
     "check my phone" mis-route from 2026-05-20.
  3. [heal_o/meds.py](heal_o/meds.py)'s `is_due_now()` — date-math.
- Add a `tests/` dir, `pytest.ini`, one fixture for a temp meds.json,
  one fixture that monkeypatches `llm.generate` to a canned response.
- Effort: ~60-90 min for the harness + ~10 tests across those three.

### 3. Make LLM fallbacks visible at demo time
- File: [heal_o/burn_responses.py:133-152](heal_o/burn_responses.py#L133-L152)
  and similar.
- Today: when `_llm_rephrase()` returns None, the user hears the
  static script. At demo time you can't tell whether Ollama died or
  the safety validator rejected the output.
- Fix: one greppable debug print per fallback path, tagged
  `[burn_responses] LLM unavailable` vs `[burn_responses] LLM rejected`.
- Effort: ~10 min. Pure observability win.

### 4. `_ask_with_mic` docstring lies
- File: [heal_o/robot.py:344-352](heal_o/robot.py#L344-L352)
- Docstring says "Holds MIC_BUSY so the wake-listener pauses." It
  does not — the caller manages MIC_BUSY. The function only catches
  the listen exception.
- Fix: rewrite the docstring or move MIC_BUSY into the function
  (cleaner — then `_handle_schedule` can drop its own try/finally
  block since `_ask_with_mic` would hold the event).
- Effort: ~5 min.

### 5. `_handle_remember` and `_handle_forget` should chime "got_it"
- Files: [heal_o/robot.py:471](heal_o/robot.py#L471),
  [heal_o/robot.py:484](heal_o/robot.py#L484)
- `_handle_schedule` opens with `speak("Let me think for a moment.")`.
  REMEMBER and FORGET have no acoustic ack — silence between wake-tone
  and the LLM reply is awkward in a demo.
- Fix: add `chime("got_it")` at the top of each, matching how
  CAMERA/QUESTION feel.
- Effort: ~5 min.

## Architecture-level — bigger lifts

### 6. `robot.py` is 788 lines doing seven jobs
Wake-loop + intent classifier + dialog state + chime + intent
helpers + six handler bodies. Splitting handlers into
`heal_o/intents/` (one module each) and the wake-loop drops to
~200 lines. Makes intents independently testable.

### 7. LLM calls block the wake-listener
Ollama on CPU is 5–15 s. During that window the robot is silent
and unresponsive. Options:
- Run LLM in a worker thread, play a soft "thinking" chime every
  3 s until the response is ready.
- Or: show a "thinking…" overlay in the preview window so the
  demo audience knows it's not frozen.

### 8. `taken_today` is in-memory only
[heal_o/meds.py:7-8](heal_o/meds.py#L7-L8) documents this as
intentional ("resets at midnight") but in practice a mid-day
process restart drops the dose-tracking. If the demo computer
hibernates or the user re-launches, meds re-fire. Persisting
`taken_today` per day to a small state file (`meds.state.json`,
gitignored) would survive restarts within the same day.

## Suggested first session (90 min)

1. Build `config.py` (#1) — ~30 min
2. Doc + chime polish (#3, #4, #5) — ~20 min
3. Pytest harness + `test_timeparse.py` (#2 step 1) — ~40 min
4. Commit.

Leaves #6, #7, #8 for a second session.

---

## Invalidated audit claims (kept for the record)

A sub-agent audit done 2026-05-25 listed three "critical" bugs.
After reading the full source files, all three are false:

- **"MIC_BUSY leaked in `_handle_schedule()`"** — Fictional. The
  function already wraps the body in `try: ... finally: MIC_BUSY.clear()`
  ([robot.py:382-468](heal_o/robot.py#L382-L468)). The early `return`s
  on lines 389 and 413 are inside the try block and pass through
  finally on exit.
- **"Race condition on Medicine state during _maybe_reload"** —
  Overstated. `_load_from_disk` already preserves `taken_today` and
  `snooze_until` across reloads when same day
  ([meds.py:162-171](heal_o/meds.py#L162-L171)), and only the ambient
  thread mutates Medicine objects during a med dialog. No two
  writers.
- **"Camera handle leak if cascade load throws"** — Overstated.
  `cv2.CascadeClassifier(path)` returns an empty classifier on bad
  path rather than raising. Even if it did raise, the leak would
  happen at most once at startup (the `is None` guard prevents
  re-entry), not "compound over hours."

The chime duplication between [robot.py:116](heal_o/robot.py#L116) and
[ambient.py:122](heal_o/ambient.py#L122) was also flagged as DRY but
is intentional — they're different sounds for different purposes,
and [ambient.py:122](heal_o/ambient.py#L122) has an explicit comment
explaining the choice.

Lesson: sub-agent audits that only read excerpts overstate severity.
Always verify against the full file before acting.
