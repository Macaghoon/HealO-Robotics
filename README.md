# Heal-O — Health Companion Robot

A voice-controlled, vision-aware student health-companion robot.
Recognizes its user, remembers what you tell it, runs a fine-tuned
burn classifier, schedules medicine and one-time reminders by voice,
and holds short follow-up conversations — all 100% offline (no API
keys, no internet at runtime).

For the **demo script** see [DEMO.md](DEMO.md).
For the **handoff doc** (architecture, decisions, tuning knobs) see
[CLAUDE.md](CLAUDE.md).

## What it does

- **Greets** the user (face detection)
- **Reminders** for hydration and posture when you're at your desk
- **Burn check (live)** — opens a camera window with classifier
  overlay, locks when confident, speaks an LLM-rephrased safety
  script, opens a follow-up conversation
- **Wake word "Heal-O"** — six intents dispatched: camera, question,
  schedule, remember, forget, sleep
- **Person identification** — recognises you vs strangers
- **Live preview window** — "what the robot sees" with face boxes
  and recognition state
- **Voice scheduling** — say "remind me to call mom at five" → robot
  asks daily-vs-once → saves to `meds.json` (recurring) or
  `reminders.json` (one-time alarm)
- **Voice memory** — "remember I'm allergic to penicillin" → stored
  in `notes.json`; injected as LLM context for natural recall

## Project structure

See [CLAUDE.md](CLAUDE.md) for the full layout. Quick summary:

```
heal_o/
├── main.py                 scripted demo entry (linear ~60s)
├── heal_o/                 the importable package (12 modules)
├── scripts/                diagnostics + one-time tools (calibration, enrollment)
├── Robotic_models/         trained models (gitignored)
│   ├── tflite/             burn classifier
│   ├── vosk/               speech-to-text models
│   └── piper/              neural TTS voice
├── demo_images/            calibration set + camera fallback
├── meds.json               your medicine schedule (gitignored)
├── notes.json              voice-saved facts (gitignored)
├── reminders.json          one-time reminders (gitignored)
└── enrolled_users/         face encodings (gitignored — biometric data)
```

## Setup (Ubuntu 20.04, ~30 minutes if downloads cooperate)

### 1. Python 3.10 via miniforge

```bash
cd ~
wget https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash
exec bash
```

### 2. Project env

```bash
cd ~/Downloads/heal_o_1/heal_o
conda create -n heal_o python=3.10 -y
conda activate heal_o
sudo apt install -y espeak-ng libportaudio2 cmake build-essential libboost-all-dev
pip install -r requirements.txt
pip install -i https://pypi.org/simple ai-edge-litert
pip install git+https://github.com/ageitgey/face_recognition_models
pip install "setuptools<70"
```

(`-i https://pypi.org/simple` is needed for ai-edge-litert because
some China-side mirrors don't carry it. The `git+` install is needed
because face_recognition's dlib model weights aren't on PyPI.
`setuptools<70` is needed because setuptools 80+ removed `pkg_resources`
which face_recognition_models still uses.)

### 3. Ollama (local LLM)

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b
```

### 4. Vosk STT model (standard en-us, ~1.8 GB)

```bash
cd ~/Downloads/heal_o_1/heal_o/Robotic_models/vosk
wget https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip
unzip vosk-model-en-us-0.22.zip
```

### 5. Piper TTS voice (~80 MB)

```bash
cd ~/Downloads/heal_o_1/heal_o
mkdir -p Robotic_models/piper && cd Robotic_models/piper
wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

### 6. Enroll your face (one-time)

```bash
cd ~/Downloads/heal_o_1/heal_o
python scripts/enroll_face.py <your_lowercase_name>
```

Follow the 5-pose prompts.

### 7. Configure your medicine schedule (optional)

```bash
cp meds.example.json meds.json
nano meds.json   # edit your schedule — top-level key must match your enrolled name
```

## Running

```bash
conda activate heal_o

# Scripted ~60s demo (for judges):
python main.py

# Always-on robot mode (for daily use / interactive demos):
python -m heal_o.robot
```

See [DEMO.md](DEMO.md) for full rehearsed flow + cheat sheet.

## Tuning behavior at runtime via env vars

| Env var | Default | What it does |
|---|---|---|
| `HEAL_O_NO_PREVIEW` | unset | Set to `1` to disable the "what the robot sees" window |
| `HEAL_O_PIPER_VOICE` | `en_US-lessac-medium` | Pick a different Piper voice (file must exist in `Robotic_models/piper/`) |
| `HEAL_O_REMINDER_FACTOR` | `1.0` | Multiplier on reminder intervals. `20` for realistic ~20-min spacing instead of demo-short |
| `HEAL_O_KEEP_STDERR` | unset | Set to `1` to see normally-suppressed libjpeg camera warnings |

## Architecture

Six modules in the always-on loop coordinate via three primitives:

- **`SPEAK_LOCK`** — serializes TTS so ambient and main thread don't talk over each other
- **`CAMERA_BUSY`** — main thread sets when burn-check needs the camera; ambient releases
- **`MIC_BUSY`** — ambient sets when running its med dialog; wake-listener pauses

All `cv2.imshow` calls happen on the main thread (cv2 HighGUI is not
thread-safe). See [CLAUDE.md](CLAUDE.md) "Phase 5c" for the architecture
rationale.

## License & credit

Student project. Uses open-source components:
- **MobileNetV2** (fine-tuned burn classifier)
- **Vosk** (Apache 2.0, alphacephei.com)
- **Piper TTS** (MIT, neural voice synthesis)
- **face_recognition** (MIT, dlib-based)
- **Ollama** + **Llama 3.1 8B** (Meta community license)
- **OpenCV** (Apache 2.0)
