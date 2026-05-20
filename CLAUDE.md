# Heal-O — context for Claude

Handoff doc so a new session understands the project in 60 seconds.
Last updated: **2026-05-20** (Phases 1–4 + 5a–5g complete, demo-ready).

## What this project is

Heal-O is a student health-companion robot demo. It runs on Linux
(laptop for dev, a small robot for final demo) and does seven things
end-to-end:

1. **Greets** the user (camera detects a face → fixed/LLM-worded greeting)
2. **Reminders** (hydration, posture) when a face is stably visible
3. **Burn check (live)**: opens a live camera window with classifier
   overlay → locks when a stable confident prediction is reached →
   speaks an LLM-rephrased safety script → opens a short follow-up
   conversation (STT + LLM + TTS, ≤3 turns) until the user ends it.
4. **Always-on wake-word mode** — say "Heal-O" → robot listens for a
   command → dispatches to camera / LLM Q&A / sleep / remember /
   schedule / forget
5. **Person identification** — recognises the enrolled user (`farhan`)
   vs strangers; strangers get a scripted greeting (5-min cooldown)
6. **Live preview window** — "what the robot sees" with face boxes and
   recognition state, viewable while the always-on loop runs
7. **Voice scheduling + memory** — say "remind me to X at TIME" →
   robot asks daily-vs-once → routes to `meds.json` (recurring with
   acknowledgment dialog) or `reminders.json` (one-time broadcast at
   the scheduled moment, regardless of presence). Also: free-form
   facts via "remember X" → `notes.json`. Voice cancellation via
   "stop reminding me about X".

Every layer has a demo-safe fallback:
- Speech → **Piper neural** → pyttsx3 → `espeak-ng` shell → plain `print`
- Camera → live capture → prepared `demo_images/` → graceful "no image"
- Classifier → ai-edge-litert → tflite-runtime → tensorflow.lite → safe spoken fallback
- LLM → Ollama generate → static safe script (on any failure or validation reject)
- STT → Vosk (auto-picks best available model) → polite close
- Face recognition → falls back to "any face" presence mode if no users enrolled
- Preview window → silently disabled if no DISPLAY or HEAL_O_NO_PREVIEW=1

## Runtime state (verified 2026-05-20)

| Piece | Value |
|---|---|
| Python | **3.10.20** in conda env `heal_o` (miniforge install at `~/miniforge3/`) |
| Activate the env | `conda activate heal_o` |
| TFLite runtime | `ai-edge-litert` (Google's post-2024 rebrand of `tflite-runtime`) |
| LLM | Local Ollama, model `llama3.1:8b` (CPU, ~5–15 s/response) |
| STT | **Vosk standard en-us 0.22** (~1.8 GB, ~6–8% WER); auto-fallback to small if missing |
| TTS | **Piper neural** voice `en_US-lessac-medium` (~80 MB, warm female) |
| Camera | `/dev/video2` = Logitech C270 (USB ID `046d:0825`) — `ROBOT_CAMERA_INDEX = 2` |
| Face recognition | `face_recognition` (dlib HoG, CPU); enrolled: `enrolled_users/farhan.npy` |

## Layout

```
heal_o/
├── main.py                     entry: warm-up LLM → greeting → reminder → burn check
├── requirements.txt
├── .gitignore
├── README.md                   user-facing
├── DEMO.md                     rehearsed demo script + cheat sheet
├── CLAUDE.md                   this file
├── meds.example.json           sample medicine schedule (committed)
├── meds.json                   actual medicine schedule (gitignored)
├── heal_o/                     the importable package
│   ├── __init__.py
│   ├── speech.py               speak() with 4-layer fallback (Piper → pyttsx3 → espeak → print)
│   ├── camera.py               presence detection + image capture (single source of truth for ROBOT_CAMERA_INDEX)
│   ├── burn_classifier.py      loads tflite/mobilenetv2_ft.tflite, classify() and classify_frame()
│   ├── burn_responses.py       per-class spoken scripts + LLM rephrase mode + safety validator
│   ├── live_burn.py            live camera window with classifier overlay + stability detector
│   ├── llm.py                  Ollama HTTP client (generate, chat, warm_up)
│   ├── audio.py                Vosk STT — listen_once() returns transcribed text; auto-picks best model
│   ├── conversation.py         multi-turn follow-up dialog after the burn check
│   ├── robot.py                Phase 4 always-on loop: wake → intent → dispatch
│   ├── ambient.py              Phase 5a/5b/5e/5g background thread: presence + recognition + reminders + one-time alarms
│   ├── face_recog.py           Phase 5b face encoding + identification (dlib-based)
│   ├── preview.py              Phase 5c "what the robot sees" window (main-thread cv2 GUI)
│   ├── meds.py                 Phase 5e scheduled medicines + daily state tracking (Medicine, Schedule, SCHEDULE singleton)
│   ├── memory.py               Phase 5f persistent notes (remember/recall, used by REMEMBER and QUESTION)
│   ├── timeparse.py            Phase 5g LLM-assisted time + intent extraction for scheduling commands
│   └── reminders.py            Phase 5g one-time reminders (alarm-style broadcast at fire_at)
├── scripts/                    diagnostics & one-off tools
│   ├── capture.py              headless single-frame capture
│   ├── live_view.py            live face-detection window (no classifier)
│   ├── list_cameras.py         which /dev/video* indexes work
│   ├── identify_cameras.py     one photo per camera to pick the right index
│   ├── detect_setup.py         hardware/software report
│   ├── calibrate_classifier.py runs classifier on one image, prints all 4 probabilities
│   └── enroll_face.py          Phase 5b one-time face enrolment (5 photos with countdown UI)
├── Robotic_models/             trained models (gitignored — large binaries)
│   ├── tflite/mobilenetv2_ft.tflite        ← production burn-classifier (~2.6 MB)
│   ├── vosk/vosk-model-en-us-0.22/         ← production STT (~2.7 GB on disk)
│   ├── vosk/vosk-model-small-en-us-0.15/   ← fallback STT (~68 MB)
│   └── piper/en_US-lessac-medium.onnx + .json   ← production TTS voice (~80 MB)
├── demo_images/                fallback images + calibration set (degree_1_*, degree_2_*, degree_3_*)
├── captures/                   runtime camera output (gitignored)
├── enrolled_users/             Phase 5b face encodings (.npy per user, biometric data — GITIGNORED)
├── notes.json                  Phase 5f voice-saved facts (gitignored)
├── reminders.json              Phase 5g one-time reminders (gitignored)
└── logs/                       runtime event logs (gitignored)
```

## Architecture (block diagram)

```
                                  ┌─────────────────────────┐
                                  │       MAIN THREAD       │
                                  │ (run_robot, listen_for_wake, │
                                  │  cv2 GUI, audio capture) │
                                  └────────────┬────────────┘
                                               │
            ┌──────────────────────────────────┼──────────────────────────────────┐
            │                                  │                                  │
            ▼                                  ▼                                  ▼
   ┌─────────────────┐              ┌─────────────────────┐            ┌────────────────────┐
   │ Wake listener   │   trigger    │  Intent dispatcher  │   intent   │  Command handlers  │
   │ (Vosk + select  │─────────────▶│  parse_intent()     │───────────▶│  (camera/Q&A/SLEEP/│
   │  on stdin)      │              │  6 intents          │            │  REMEMBER/SCHEDULE/│
   └─────────────────┘              └─────────────────────┘            │  FORGET)           │
            │                                                          └────┬───────────────┘
            │ preview.tick()                                                 │
            ▼                                                                │
   ┌─────────────────┐                                              ┌────────┴────────┐
   │  preview.py     │  push(frame, state, faces)                   │                 │
   │  (main thread   │◀────────────────────────────────────────┐    ▼                 ▼
   │   cv2.imshow)   │                                         │  llm.py            live_burn.py
   └─────────────────┘                                         │  (Ollama)          (cv2 main thread)
                                                               │
   ┌─────────────────┐                                         │      ┌──────────────────┐
   │ AmbientLoop     │ ─── pushes preview frames               │      │  burn_classifier │
   │ (background     │                                         │      │  + responses     │
   │  thread)        │ ─── reads meds.SCHEDULE, reminders, ────┘      │  + conversation  │
   │                 │     memory                                     └──────────────────┘
   │ camera_busy ◀───────── coordinated with main on cv2 / V4L2
   │ mic_busy    ◀───────── coordinated with wake-listener
   │ speak_lock  ◀───────── shared lock around TTS
   └─────────────────┘
            │
            ▼
   ┌───────────────────────────────────────┐
   │  Data layer (JSON files on disk)      │
   │  meds.json  notes.json  reminders.json│
   │  enrolled_users/*.npy                 │
   └───────────────────────────────────────┘
```

Three coordination primitives in `robot.py`:
- `SPEAK_LOCK` — serializes TTS so two threads can't talk over each other
- `CAMERA_BUSY` — main thread sets when burn-check needs the camera; ambient releases
- `MIC_BUSY` — ambient sets when running its med-acknowledgment / SCHEDULE dialogs; wake-listener pauses

## Burn classifier facts (verified from the .keras config before its deletion)

- Input: 224×224×3, MobileNetV2 preprocessing → `[-1, 1]` scaling
- Output: 4-class softmax
- Architecture: MobileNetV2 (1.00, 224, `pooling=avg`) → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.3) → Dense(4, softmax)
- Loss in training: `SparseCategoricalCrossentropy`
- Stages exported: `_base` (ImageNet only), `_stage1` (head trained), **`_ft` (fully fine-tuned, the production one)**

## ✓ Label order — verified correct

`LABELS = ["degree_1", "degree_2", "degree_3", "no_burn"]` in
[heal_o/burn_classifier.py:60](heal_o/burn_classifier.py#L60) is **confirmed**.
See full calibration evidence in the project git history (5/7 correct,
2 mismatches were off-by-one *down* in severity — characteristic
under-prediction on edge cases, never random swaps).

## Phase status (all green)

| Phase | What it does | File(s) |
|---|---|---|
| **1 — Live camera mode** | window + classifier overlay, stability detector (6/6 frames @ ≥65%), lock + speak | `live_burn.py` |
| **2 — LLM-rephrased voice** | Ollama, safety system prompt + validator, silent fallback to static script | `llm.py`, `burn_responses.py` |
| **3 — Two-way conversation** | Vosk STT, multi-turn dialog (≤3 turns), chat-style LLM, end-phrase detection | `audio.py`, `conversation.py` |
| **4 — Always-on robot mode** | Wake-word "Heal-O" (+ variants), 6-intent dispatch, Enter-keypress manual fallback, audio chimes, per-command try/except | `robot.py` |
| **5a — Ambient awareness** | Background thread, hydration / posture reminders on stable face presence, chime+pause UX | `ambient.py` |
| **5b — Person identification** | dlib face recognition, `scripts/enroll_face.py`, stranger greeting w/ 5-min cooldown | `face_recog.py` |
| **5c — Live preview window** | Single-thread cv2 GUI: ambient pushes frames, main thread renders | `preview.py` |
| **5d — Warm neural voice** | Piper TTS streaming chunk-by-chunk; voice swappable via `HEAL_O_PIPER_VOICE` | `speech.py` |
| **5e — Scheduled medicine + acknowledgment dialog** | `meds.json` per-user schedule, ambient asks "did you take it" via `MIC_BUSY`, daily state | `meds.py`, `ambient.py` |
| **5f — Voice memory + stop-medicine** | `notes.json` for facts, FORGET intent disables med (`enabled: false` in `meds.json`) | `memory.py` |
| **5g — LLM scheduling + one-time reminders** | SCHEDULE intent: LLM extracts action+time, read-back, daily/once dialog, routes to `meds.json` or `reminders.json`. One-time fires alarm-style (no presence required). | `timeparse.py`, `reminders.py` |

## Wake → command flow (Phase 4)

Two entry points:

- `python main.py` — **scripted** demo: greet → reminder → live burn
  check → conversation. Linear, ~60s, great for a judging-panel demo.
- `python -m heal_o.robot` — **always-on** mode (preferred): wake word,
  intent dispatch, ambient awareness, preview window.

The intent dispatcher [heal_o/robot.py:parse_intent](heal_o/robot.py)
recognises six intents, in this order:

| Order | Intent | Trigger | Action |
|---|---|---|---|
| 1 | **FORGET** | "stop reminding me about X", "I don't take X", "I stopped X" | Sets `enabled=false` on the matching `Medicine` in `meds.json`. |
| 2 | **SCHEDULE** | "remind me to X at TIME", "schedule X at TIME", "set a reminder for X" | LLM extracts action+time. Asks read-back. Asks daily-or-once. Routes to `meds.json` (daily) or `reminders.json` (once). |
| 3 | **REMEMBER** | "remember X", "save that X", "note that X" | Appends to `notes.json`. Later included in QUESTION LLM context. |
| 4 | **SLEEP** | "bye", "thank you", "good night", "go to sleep" | Speaks brief sign-off, back to wake-listening. |
| 5 | **CAMERA** | "see this", "look at this/my", "scan this", or any of `burn`/`wound`/`skin`/`blister`/`hurt` | Opens live burn-check window, classifies, speaks result, runs follow-up conversation. |
| 6 | **QUESTION** | Anything else (catch-all) | LLM Q&A. Memory + active meds injected as context for personalized recall. |

UNKNOWN: empty/no-transcription → "Sorry, I did not catch that."

## Phase 5c — single-thread cv2 GUI architecture (IMPORTANT)

OpenCV's HighGUI is NOT thread-safe. We learned this the hard way: an
earlier design had the ambient thread doing `cv2.imshow` for the
preview while the main thread did `cv2.imshow` for the burn-check
window. They collided and froze during the hand-off, even with a
`threading.Lock` mediating cv2 calls. Locks prevent *concurrent* calls
but X11/Qt state still gets corrupted by cross-thread use.

**Current design:** `heal_o/preview.py` is a module-level singleton:
- `push(frame, state, face_rects)` — ambient thread calls every poll
- `tick()` — **main thread** calls between audio chunks; renders the latest pushed frame
- `close()` — main thread calls before opening another cv2 window (e.g. burn check)

Ambient thread does **zero** cv2 GUI work. Main thread does **all** cv2 GUI work.

Future-Claude: **never** add a second thread that calls `cv2.imshow`,
`cv2.namedWindow`, `cv2.destroyWindow`, or `cv2.waitKey`.

## Phase 5g — scheduling design

When user says "remind me to ___":

1. LLM extracts `{action, hour, minute, ampm, frequency}` from the raw
   transcript (robust to Vosk number-misheard like "lemon" for "eleven").
2. AM/PM **rule (b)**: if user didn't specify, pick the **next future
   occurrence**. So "eleven" at 3 PM → 11 PM tonight (closer than
   11 AM tomorrow).
3. Read-back: "Got it. <action> at <human time>. Is that right?"
4. If confirmed: ask "Daily medicine or one-time reminder?"
5. Daily → ask for notes → append to `meds.json`. Phase 5e dialog
   takes over from there.
6. Once → save to `reminders.json` with `fire_at` ISO timestamp.

**One-time reminders broadcast at the scheduled moment regardless of
presence** (alarm semantics). Medicines still require presence
(intentional — reminding an empty room about a daily med is spammy;
alarming for "call mom at 5pm" is the whole point).

## ⚠️ Speech preferences

- **Piper is the primary TTS.** Voice file at `Robotic_models/piper/<voice>.onnx`.
  Swappable via `HEAL_O_PIPER_VOICE` (default `en_US-lessac-medium`, warm female).
- Falls back through pyttsx3 → espeak → print if Piper can't load.
- **No confidence percent in speech.** Confidence prints to console only.
- LLM rephrasing is enabled by default in `respond()`. Falls back
  silently to the static script on any validation reject.
- `_FORBIDDEN_PHRASES` in `burn_responses.py` blocks specific phrasings
  (e.g. "definitely", "guaranteed", "take ibuprofen"). Extend cautiously.

## Tuning knobs (places future-Claude will likely want to adjust)

| File | Knobs | Effect |
|---|---|---|
| [heal_o/live_burn.py:30-34](heal_o/live_burn.py#L30-L34) | `INFER_EVERY_N_FRAMES`, `STABILITY_WINDOW`, `STABILITY_MIN_CONFIDENCE`, `MAX_RUNTIME_SEC`, `LOCK_DISPLAY_SEC` | How quickly/strictly the live mode locks a prediction |
| [heal_o/audio.py:32-34](heal_o/audio.py#L32-L34) | `MAX_LISTEN_SEC`, `SILENCE_AFTER_SPEECH`, `INITIAL_WAIT_SEC` | Mic timing during STT |
| [heal_o/audio.py:36-44](heal_o/audio.py#L36-L44) | `_VOSK_CANDIDATES` | Order of Vosk models to try; first available wins |
| [heal_o/burn_responses.py:9](heal_o/burn_responses.py#L9) | `LOW_CONFIDENCE` | Threshold below which to use the cautious fallback script |
| [heal_o/llm.py:18-21](heal_o/llm.py#L18-L21) | `DEFAULT_MODEL`, `DEFAULT_TIMEOUT` | Which Ollama model and how long to wait |
| [heal_o/conversation.py:23](heal_o/conversation.py#L23) | `MAX_TURNS`, `END_PHRASES` | Conversation bounds and exit triggers |
| [heal_o/robot.py:38-43](heal_o/robot.py#L38-L43) | `WAKE_WORDS` | Variants that wake the robot |
| [heal_o/robot.py:91-110](heal_o/robot.py#L91-L110) | `SLEEP_WORDS`, `QUESTION_STARTERS`, `CAMERA_PHRASES`, `CAMERA_WORDS`, `SCHEDULE_PATTERNS`, `REMEMBER_PATTERNS`, `FORGET_PATTERNS` | Intent dispatch keywords |
| [heal_o/robot.py:35-36](heal_o/robot.py#L35-L36) | `WAKE_SESSION_SEC`, `COMMAND_MAX_SEC` | Wake-listener session length and command capture cap |
| [heal_o/ambient.py:40-44](heal_o/ambient.py#L40-L44) | `PRESENCE_POLL_SEC`, `STABLE_PRESENCE_FRAMES`, `PRE_SPEAK_PAUSE_SEC` | Ambient face-detection cadence; stable-presence threshold; chime-to-speech beat |
| [heal_o/ambient.py:60-62](heal_o/ambient.py#L60-L62) | `PREVIEW_FPS` | Preview window display rate (default 10 FPS) |
| [heal_o/ambient.py:63-86](heal_o/ambient.py#L63-L86) | `DEFAULT_REMINDERS` (hydration/posture) | Multiplied by env `HEAL_O_REMINDER_FACTOR` (default 1.0 = demo-short; 20 = realistic) |
| [heal_o/ambient.py:50-55](heal_o/ambient.py#L50-L55) | `STRANGER_GREETING`, `STRANGER_COOLDOWN_SEC` | Stranger greeting text and re-greet interval |
| [heal_o/face_recog.py:33](heal_o/face_recog.py#L33) | `DEFAULT_TOLERANCE` | Face match threshold (0.55 moderate; 0.6 library default; 0.45 strict) |
| [heal_o/speech.py:24](heal_o/speech.py#L24) | `PIPER_VOICE` (via env `HEAL_O_PIPER_VOICE`) | Piper voice file selection |
| [heal_o/meds.py:42-45](heal_o/meds.py#L42-L45) | `WINDOW_MINUTES`, `REMINDER_DEBOUNCE_SEC` | How long after a scheduled time a med stays "due"; suppress rapid re-fires |

## Speed notes

- **Llama 3.1 8B on CPU**: ~5–15 s per response.
- **Vosk standard (en-us-0.22)**: ~6–8% WER vs ~12–15% for small. Better commands; same wake latency.
- **Piper synthesis**: real-time on CPU, streams chunks so audio starts within ~500 ms even for long sentences.
- **GPU**: NVIDIA RTX 40-series mobile present but blocked by Secure Boot. User chose not to disable. Ollama would auto-detect if unblocked.

## How to run things

```bash
# Always activate the env first
conda activate heal_o

# Full scripted demo (greeting → reminder → live burn check → conversation)
python main.py

# Always-on robot mode (wake-word + intent dispatch + ambient + preview)
python -m heal_o.robot

# Always-on without the preview window (lower CPU, headless-friendly)
HEAL_O_NO_PREVIEW=1 python -m heal_o.robot

# Use a different Piper voice
HEAL_O_PIPER_VOICE=en_US-amy-medium python -m heal_o.robot

# Realistic reminder intervals (20× the defaults)
HEAL_O_REMINDER_FACTOR=20 python -m heal_o.robot

# One-time setup: enroll your face for Phase 5b
python scripts/enroll_face.py farhan

# Test pieces in isolation
python -m heal_o.speech              # Piper voice test
python -m heal_o.camera              # camera only
python -m heal_o.audio               # STT (say something)
python -m heal_o.llm                 # LLM ("hello" prompt)
python -m heal_o.burn_classifier IMG # single image
python -m heal_o.timeparse "remind me to call mom at five"   # parser test

# Calibration / diagnostics
python scripts/calibrate_classifier.py demo_images/degree_2_2.jpg
python scripts/list_cameras.py
python scripts/detect_setup.py       # run on the robot
```

## Environment variables of interest

- `HEAL_O_KEEP_STDERR=1` — disables the libjpeg warning suppression in
  live mode (for debugging camera issues)
- `HEAL_O_REMINDER_FACTOR` — multiplier on the ambient-reminder intervals
  (default 1.0 = demo-short ~60–120s; set to `20` for ~20–40 min realistic)
- `HEAL_O_NO_PREVIEW=1` — disables the "what the robot sees" window
- `HEAL_O_PIPER_VOICE=<voice_name>` — picks a different Piper voice
  from `Robotic_models/piper/` (default `en_US-lessac-medium`)

## Hardware notes

- Robot camera: Logitech C270 (USB ID `046d:0825`), opened at
  `cv2.VideoCapture(2, cv2.CAP_V4L2)` with MJPG fourcc. Constants in
  [heal_o/camera.py:44](heal_o/camera.py#L44) — single source of truth.
- A loud warning prints if the opened device's kernel name doesn't
  contain `046d:0825`.
- NVIDIA GPU (RTX 40-series mobile, device id `25ad`) blocked by Secure
  Boot. Demo runs on CPU.
- Mic for STT: laptop built-in mic by default; any sounddevice-visible.

## Known quirks / debugging tips

- **face_recognition install**: PyPI has the wrapper but not the dlib
  model weights. Run `pip install git+https://github.com/ageitgey/face_recognition_models`
  separately. Then `pip install "setuptools<70"` if `pkg_resources`
  imports fail (setuptools 80+ removed that module).
- **HuggingFace / GitHub blocked from China**: use mirrors. For Piper
  voices: swap `huggingface.co` → `hf-mirror.com`. For GitHub
  git+https installs: `github.com` → `ghproxy.com/https://github.com`.
- **OpenCV "Corrupt JPEG data" warnings**: harmless; suppressed during
  live mode via fd-2 redirect. Set `HEAL_O_KEEP_STDERR=1` to see them.
- **`pip install ai-edge-litert` from aliyun**: not mirrored. Use real
  PyPI: `pip install -i https://pypi.org/simple ai-edge-litert`.
- **cv2 GUI from a non-main thread**: don't. See Phase 5c above.
- **Schedule key mismatch**: ensure `meds.json` top-level user keys
  match the **lowercase** enrolled face name (`farhan`, not `farham`).
  Mismatches silently skip all reminders for that user.

## Recent decisions log

Compressed — see git for full history.

- **2026-05-18 to 2026-05-19** — Project bootstrap. Reorganized layout,
  added requirements/gitignore, wired burn classifier. Installed
  Python 3.10 via miniforge after deadsnakes PPA failed. Switched
  TFLite to `ai-edge-litert`. Calibrated label order against 6
  user-labelled images — alphabetical default confirmed correct.
- **2026-05-19** — Phases 1–4 built: live mode + LLM rephrase + Vosk
  STT conversation + always-on with wake-word and 4-intent dispatch.
- **2026-05-19** — Phases 5a + 5b: ambient awareness with reminders,
  face recognition with stranger handling. `face_recognition` install
  needed extra git+ for model weights and `setuptools<70` for
  `pkg_resources`.
- **2026-05-19** — Phase 5c: discovered cv2 HighGUI thread-unsafety
  the hard way. Refactored to single-thread cv2: ambient pushes
  frames to `preview.py`, main thread renders. Vosk upgraded from
  small to standard (en-us-0.22) for better command recognition.
- **2026-05-19** — Phase 5d: Piper neural TTS as primary speech layer.
  Voice `en_US-lessac-medium` (warm female). 4-layer fallback chain.
- **2026-05-20** — Phase 5e: per-user scheduled medicines with
  acknowledgment dialog. New `MIC_BUSY` event so the wake-listener
  pauses while ambient runs its med dialog.
- **2026-05-20** — Phase 5f: voice memory (notes.json) via REMEMBER
  intent. Voice cancellation via FORGET intent: sets `enabled: false`
  on the named medicine.
- **2026-05-20** — Phase 5g: LLM-assisted SCHEDULE intent. AM/PM
  rule (b) = next future occurrence. Daily-vs-once dialog. One-time
  reminders alarm-broadcast regardless of presence (`reminders.json`).
- **2026-05-20** — Fixed CAMERA false positives: tightened
  `CAMERA_PHRASES` to require deictic suffixes (`this`/`my`/`here`)
  so "check my phone" no longer mis-routes.
- **2026-05-20** — Fixed user-key typo: `meds.json` was using `farham`
  but enrolled face is `farhan`. Schedule now matches.
