# Heal-O — Demo Script & Cheat Sheet

Practical guide for running the demo. Print or keep on a second screen.

## Pre-demo checklist (do once, 5 minutes before showtime)

```bash
conda activate heal_o                                       # always first
nvidia-smi 2>/dev/null | head -2 || echo "GPU off (CPU mode)"
ls Robotic_models/tflite/mobilenetv2_ft.tflite              # burn model present?
ls Robotic_models/vosk/vosk-model-en-us-0.22/               # STT present?
ls Robotic_models/piper/en_US-lessac-medium.onnx            # TTS present?
ls enrolled_users/farhan.npy                                # face enrolled?
curl -s http://localhost:11434/api/version                  # Ollama running?
```

All five must succeed. If Ollama isn't running: `ollama serve` in another terminal, then `ollama run llama3.1:8b "ready?" >/dev/null 2>&1` to pre-load.

## Two ways to run

| Mode | Command | When to use |
|---|---|---|
| **Scripted** | `python main.py` | Tight 60-second judging-panel demo. Linear flow: greet → reminder → burn check → conversation. |
| **Always-on** | `python -m heal_o.robot` | Interactive demo. Show all six intents. Feels like a real robot. |

## Recommended demo flow (always-on, ~5–7 min)

### Scene 1 — Cold start (30 s)

```bash
python -m heal_o.robot
```

You'll hear: *"Hi, I am Heal-O. Call me when you need me, or press Enter."*

The preview window opens showing your face with a green "USER: FARHAN" banner. Reminders are listed in the console.

**Stage cue**: stand in front of the camera. Within ~5 s the green box tracks your face and recognition state flips to "USER: FARHAN".

### Scene 2 — Wake word + simple Q&A (30 s)

Say: **"Heal-O"**

Listen for the chime + *"Yes?"*.

Say: **"what is a second degree burn?"**

Wait ~10 s (LLM is on CPU). Heal-O gives a brief safe answer ending with "ask a medical professional."

### Scene 3 — Live burn check (1 min)

Say: **"Heal-O"**

After *"Yes?"* say: **"see this"** or **"look at this burn"**

The preview closes. Burn-check window opens with the live classifier overlay. Hold a printed burn image (or a `demo_images/degree_2_2.jpg` on your phone screen) in front of the camera.

When the prediction locks at ≥65% for 6 consecutive frames → Heal-O speaks the matching script.

Then it asks: *"Do you have any questions about this?"* Try:
- *"how do I treat it?"* (LLM answer, all safe)
- *"no thanks"* (ends conversation)

### Scene 4 — Voice memory (45 s)

Say: **"Heal-O"** → **"remember I am allergic to penicillin"**

Heal-O: *"Okay, I will remember: I am allergic to penicillin."*

Say: **"Heal-O"** → **"what am I allergic to?"**

Heal-O (with notes injected as LLM context): *"Based on what you told me, you mentioned you are allergic to penicillin. Please confirm with a medical professional."*

### Scene 5 — Schedule a one-time reminder (1 min)

Say: **"Heal-O"** → **"remind me to call mom at five"**

Heal-O: *"Let me think for a moment."* … *"Got it. Call mom at 5 PM today. Is that right?"*

Say: **"yes"**

Heal-O: *"Is this a daily medicine, or a one-time reminder?"*

Say: **"once"** (or "just today")

Heal-O: *"Okay. I will remind you to call mom at 5 PM today."*

Check `reminders.json` — the new pending entry is there. At 5 PM exactly, Heal-O will speak the reminder regardless of whether you're in front of the camera (alarm semantics).

### Scene 6 — Stop a medicine (30 s)

(Requires `meds.json` to already have e.g. Vitamin D enabled for user `farhan`.)

Say: **"Heal-O"** → **"stop reminding me about vitamin D"**

Heal-O: *"Okay, I will stop reminding you about Vitamin D…"*

Verify in `meds.json`: the Vitamin D entry now has `"enabled": false`.

### Scene 7 — Stranger handling (optional, 30 s)

Have a friend stand in front of the camera. Preview banner flips to orange "STRANGER".

Heal-O: 🔔 *"Hello, I do not recognise you. If you need help, please ask a medical professional."*

(Cooldown is 5 minutes — won't fire again for the same stranger during the demo.)

### Scene 8 — Sleep (10 s)

Say: **"Heal-O"** → **"thank you"** or **"good night"**

Heal-O: *"Okay, I will rest. Call me anytime."*

Quietly returns to listening. Demo done.

To exit completely: Ctrl-C in the terminal.

---

## Intent cheat sheet

| You say | Intent | What happens |
|---|---|---|
| "see this", "look at this/my", "scan this" | CAMERA | Live burn check |
| "what is X", "how do I", "tell me about" | QUESTION | LLM Q&A with memory/meds context |
| "remember X", "save that X", "note that X" | REMEMBER | Saves to notes.json |
| "remind me to X at TIME", "schedule X at TIME" | SCHEDULE | Asks daily-or-once, routes accordingly |
| "stop reminding me about X", "I don't take X anymore" | FORGET | Disables med (enabled: false) |
| "bye", "thank you", "good night" | SLEEP | Brief sign-off, back to listening |

## What every test command should produce

| Test | Expected console line | Expected speech |
|---|---|---|
| "Heal-O" (wake) | `[wake] partial: 'hello'` (or similar variant) | "Yes?" |
| "see this" | `[robot] Intent: CAMERA` | "Let me have a look…" |
| "what is a burn" | `[robot] Intent: QUESTION` | LLM reply (~10 s pause first) |
| "remember X" | `[robot] Intent: REMEMBER` + `[memory] saved: 'X'` | "Okay, I will remember: X." |
| "remind me to X at TIME" | `[robot] Intent: SCHEDULE` | "Let me think for a moment." then read-back |
| "stop reminding me about X" | `[robot] Intent: FORGET` | "Okay, I will stop reminding you about X." |
| "bye" | `[robot] Intent: SLEEP` | "Okay, I will rest." |

## If something goes wrong — fallbacks

| Symptom | What to do |
|---|---|
| Wake word doesn't trigger | Press **Enter** on the terminal. Manual wake fires the same flow. |
| Heal-O misheard your command | Just say "Heal-O" again and repeat. The wide WAKE_WORDS list catches misheard variants. |
| LLM takes forever | Worst case ~30 s on first call (model load). Subsequent calls are 5–15 s. Acknowledge the wait to the judges. |
| Camera doesn't open / preview is black | Ctrl-C, run `python scripts/list_cameras.py`, confirm `/dev/video2` works. Update `ROBOT_CAMERA_INDEX` in `heal_o/camera.py` if it changed. |
| Burn check predicts the wrong class | The fine-tuned model under-classifies severity by one on edge cases (known weakness). Try a different image. |
| Heal-O still speaks robotic voice | `python -m heal_o.speech` should print `Active mode: piper`. If it says `pyttsx3` or `espeak`, the Piper voice file is missing — check `Robotic_models/piper/`. |
| Ollama not reachable mid-demo | Reminders + camera + STT still work; only LLM responses fall back. Tell judges this is the safety net. |
| Heal-O won't stop talking | Ctrl-C. The graceful shutdown takes ~1 s. |

## Things to mention to judges (talking points)

- **All offline**: no internet calls at runtime. Privacy + no API costs.
- **Demo-safe layering**: every component has a fallback (4-layer speech, 3-layer classifier runtime, presence-or-time reminders, static-script LLM fallback).
- **Safety validator**: every LLM response is checked for required phrases ("medical professional"), forbidden ones ("definitely", "take ibuprofen"), and length. Failed validation silently falls back to a hand-written safe script — user never hears unvetted output.
- **Person recognition + per-user schedules**: the system architecture supports multiple enrolled users, each with their own medicine schedule. Demo is single-user but the data structures are multi-user.
- **Voice scheduling with read-back**: LLM extracts intent from noisy STT transcripts, robot reads back its understanding to catch misinterpretations before saving.
- **Single-thread cv2 GUI**: discovered HighGUI thread-unsafety the hard way; current architecture routes all cv2 calls through the main thread.
- **The architectural diagram is in CLAUDE.md** if asked.

## Post-demo todo

The list of things to do *after* the demo wraps:

- [ ] **Dress rehearsal in 5 lighting conditions** (face recognition is light-sensitive)
- [ ] **Stress tests**: kill Ollama mid-conversation, unplug camera mid-burn-check, fill disk
- [ ] **Visual thinking indicator** in the preview window when LLM is processing
- [ ] **Visual badge** on preview when a med is pending acknowledgment
- [ ] **Daily summary** at sleep time ("today you took 3 of 4 medicines")
- [ ] **Multi-user exercise** — enroll a second face, verify per-user reminders
- [ ] **Voice cancel one-time reminder** — DONE (see "Bonus features" below)
- [ ] **Voice re-enable a stopped medicine** — DONE (see "Bonus features" below)
- [ ] **Recorded backup video** of the demo
- [ ] **Tag the release** in git: `git tag v1.0-demo` once you have a git repo
- [ ] **systemd service** so the robot auto-starts on power-on
- [ ] **Port to robot hardware** (if applicable)
- [ ] **GPU unblock**: BIOS reboot to disable Secure Boot → 10× LLM speedup (user explicitly opted out)
