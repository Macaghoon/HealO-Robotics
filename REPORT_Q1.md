# Q1 — Robotics Application, Objectives, Techniques, and Setup

## 1.1  Application: Heal-O — a Health-Companion Robot

**Heal-O** is an autonomous health-companion robot built on the
Jupiter Robot 2 (pro) platform. It recognises the user by face,
listens for a spoken wake word ("Heal-O"), classifies short
voice commands into seven intents, and responds with synthesised
speech. Specialised behaviours include a live burn check (camera
+ deep-learning classifier + safety dialog), recurring medicine
reminders with an acknowledgement dialog, free-form voice memory
("remember I am allergic to penicillin"), and one-time alarms
("remind me to call mom at 5 PM").

### Objectives

1. **Demonstrate end-to-end multi-modal AI on a real autonomous
   robot.** Vision, speech, and reasoning must run together in
   real time, coordinated by ROS topics and services.
2. **Be useful in a student-care scenario, not just a tech demo.**
   Every spoken response is safety-validated and, on medical
   topics, always recommends a professional.
3. **Run fully offline.** Local LLM (Ollama llama3.1:8b),
   local STT (Vosk), local TTS (Piper). No cloud dependency, no
   PII leaving the device — important for medical context.
4. **Stay demo-safe.** Every layer has a fallback (e.g. Piper →
   pyttsx3 → espeak → print) so a missing dependency never bricks
   the demo.

### Scope

| In scope | Out of scope |
|---|---|
| Face presence + recognition for one enrolled user | Multi-person tracking, crowd handling |
| Live burn classification (4 classes: degree 1/2/3, no burn) | Diagnosis, prescriptions, treatment plans |
| Wake-word + 7-intent voice dialog | Continuous chat, long-form conversation |
| Scheduled medicines + one-time alarms | Pill dispensing, actuation |
| Speak responses + acknowledgement dialogs | Robot navigation, manipulation |

## 1.2  Techniques, Algorithms, and Models

### Computer vision (3 techniques)

| Task | Technique | Model / library |
|---|---|---|
| **Person presence** (every frame) | Haar cascade face detection | OpenCV `haarcascade_frontalface_default.xml` |
| **Person recognition** (identify enrolled users) | Deep face embedding + cosine match | `face_recognition` (dlib HoG + ResNet-29 128-D embedding) |
| **Burn classification** (on-demand) | Transfer-learned CNN | MobileNetV2 (ImageNet pre-train) → dense head, fine-tuned on a small burn dataset to a 4-class softmax, exported as `mobilenetv2_ft.tflite` |

Image acquisition is via OpenCV V4L2 (Logitech C270 USB webcam,
640×480 MJPG) when running on the laptop, and via the Jupiter
camera driver's `/usb_cam/image_raw` topic when running on the
robot. The two paths are interchangeable by remapping a single
ROS parameter.

### Speech processing (3 techniques)

| Task | Technique | Model / library |
|---|---|---|
| **Wake-word detection + command capture** (STT) | Offline acoustic model + KaldiRecognizer | Vosk standard `en-us-0.22` (~1.8 GB, ~6–8 % WER); automatic fallback to `small-en-us-0.15` if the large model is missing |
| **Speech synthesis** (TTS) | Neural ONNX vocoder | Piper `en_US-lessac-medium` (~80 MB, warm female voice). Four-layer fallback: Piper → pyttsx3 → `espeak-ng` shell → plain print |
| **Voice-coordination** | Cooperative `MIC_BUSY` event | Custom — the wake-listener cooperatively pauses while ambient dialogs (e.g. medicine acknowledgement) own the microphone |

### Reasoning / decision-making (4 techniques)

| Task | Technique |
|---|---|
| **Intent classification** | Ordered regex match (FORGET → SCHEDULE → REMEMBER → SLEEP → QUESTION → CAMERA) on the transcribed command, with explicit anti-collision heuristics (e.g. "stop reminding me" wins over "stop = SLEEP") |
| **Q&A response** | Local LLM (Ollama llama3.1:8b) with a safety system prompt, output validated (must mention "medical professional", must not contain forbidden phrases like "definitely" or "guaranteed"); falls back to a static safe script on validation reject |
| **Scheduling extraction** | LLM-based time parsing — robust to STT errors like "eleven" → "lemon"; AM/PM ambiguity resolved by "next future occurrence" rule |
| **Burn-result narration** | LLM-rephrased safety script with a hard-coded fallback; severity-aware (degree 3 always says "urgent attention") |

## 1.3  Experimental Setup

### Hardware

- **Robot:** Jupiter Robot 2 (model: pro). Mobile base + IMU +
  LIDAR + USB webcam (Logitech C270 family) + microphone +
  speaker. Runs Ubuntu 20.04 with ROS Noetic on board.
- **Compute:** Onboard CPU (the demo runs CPU-only because the
  development laptop's NVIDIA GPU is blocked by Secure Boot;
  Ollama auto-detects GPU when available).
- **Network:** Local-only. Ollama, Vosk, and Piper all run on the
  same machine; no cloud calls during operation.

### Software stack

```
   ┌──────────────────────────────────────────────────────┐
   │             ROS Noetic on Ubuntu 20.04                │
   │  ┌──────────────────────────────────────────────┐    │
   │  │           heal_o_ros (this package)          │    │
   │  │  7 nodes · 5 topics · 3 services · /heal_o ns │    │
   │  └─────────────┬────────────────────┬───────────┘    │
   │                │                    │                │
   │  ┌─────────────▼──────────┐  ┌──────▼────────────┐   │
   │  │    jupiterobot2_*      │  │  heal_o (Python)  │   │
   │  │   (camera, base, etc)  │  │  burn classifier, │   │
   │  └────────────────────────┘  │  Vosk, Piper,     │   │
   │                              │  Ollama client    │   │
   │                              └───────────────────┘   │
   └──────────────────────────────────────────────────────┘
```

### ROS architecture (also see Q3 / Q4)

```
                  /heal_o/image_raw            /heal_o/presence
   ┌────────────┐  (sensor_msgs/  ┌────────────┐ (heal_o_ros/  ┌────────────┐
   │ camera_node├─────Image)─────▶│ vision_node├──Presence)───▶│ dialog_node│
   └────────────┘                 └─────┬──────┘               └─────┬──────┘
                                        │                            │
                                        └── classify_burn srv ◀──────┤
                                                                     │
                                        /heal_o/wake (Empty)         │
   ┌────────────┐ ──────────────────────────────────────────────────▶│
   │  stt_node  │                                                    │
   └─────┬──────┘ /heal_o/transcript     ┌─────────────┐             │
         └─────── (std_msgs/String) ────▶│ intent_node │             │
                                         └──────┬──────┘             │
                                  /heal_o/intent│                    │
                                                ▼                    │
                                         (heal_o_ros/Intent) ────────┤
                                                                     │
                                       tts_node ◀── speak_text srv ──┤
                                       llm_node ◀── llm_query srv ───┘
```

> 📸 **Replace the ASCII diagram above with a properly drawn
> block diagram (e.g. in draw.io or PowerPoint) for the final
> report submission.**

### Physical layout (suggested camera setup)

```
                    ┌─────────────────────────┐
                    │  Jupiter Robot 2 (pro)   │
                    │  ┌─────┐                 │
                    │  │ cam │  ← C270 at ~head height
                    │  └─────┘                 │
                    │  ┌───────────────┐       │
                    │  │ touchscreen / │       │
                    │  │  speaker      │       │
                    │  └───────────────┘       │
                    │   mic on top             │
                    │  ╔══════╗  ╔══════╗      │
                    │  ║wheel ║  ║wheel ║      │
                    │  ╚══════╝  ╚══════╝      │
                    └───────────┬─────────────┘
                                │
                       user stands ~0.5–1 m
                       in front of the camera
```

> 📸 **Replace this with an actual photo of the robot in your
> demo setting for the final submission.**

## 1.4  Testing Scenarios

The application is exercised through six scripted scenarios. Each
maps to one of the seven dispatched intents (plus the always-on
ambient pipeline) and is the same set captured in the 5-minute
demo video (Q6).

| # | Scenario | Trigger | Expected behaviour | Components touched |
|---|---|---|---|---|
| 1 | **Cold start + greeting** | Launch + walk in front of the camera | `vision_node` flips Presence from `no_face` → `<name>`; dialog speaks the startup greeting | camera_node, vision_node, dialog_node, tts_node |
| 2 | **Wake-word + LLM Q&A** | Say "Heal-O … what is a second degree burn?" | Acknowledgement chime → "Let me think" → 20–50 word safe answer ending with "ask a medical professional" | stt_node, intent_node, dialog_node, llm_node, tts_node |
| 3 | **Live burn check** | Say "Heal-O … see this burn" while holding a printed sample image to the camera | Dialog requests `classify_burn` service → spoken caution + "see a medical professional" | stt_node, intent_node, dialog_node, vision_node (classify_burn srv), tts_node |
| 4 | **Recurring medicine reminder** | A medicine scheduled in `meds.json` becomes due while the user is in front of the camera | Ambient dialog asks "did you take it?" → user answers → state updated | vision_node (presence), heal_o.meds, dialog_node, tts_node |
| 5 | **One-time scheduling** | Say "Heal-O … remind me to call mom at five" | LLM extracts action+time → read-back → user confirms → reminder fires at the scheduled moment | stt_node, intent_node, dialog_node, llm_node (extraction), heal_o.reminders, tts_node |
| 6 | **Voice memory** | Say "Heal-O … remember I am allergic to penicillin" | Fact persisted to `notes.json`; later "Heal-O … what am I allergic to?" returns it via Q&A | stt_node, intent_node, dialog_node, heal_o.memory, tts_node |

### Acceptance criteria

- **End-to-end latency**: ≤ 1 s from wake word to "Yes?" acknowledgement;
  5–15 s for LLM responses on CPU.
- **Burn classifier**: predicts the dominant class with ≥ 65 %
  confidence on the calibration set of 6 user-labelled images
  (5/6 correct verified during development).
- **Safety**: every spoken response on a medical topic must
  contain the substring "medical professional" / "doctor" /
  "nurse" — enforced by `heal_o.burn_responses._validate()` and
  `heal_o.conversation._validate_followup()`. Validation failure
  falls back to the static safe script.
- **Graceful degradation**: with Ollama down, Vosk missing, or
  the camera unplugged, the system either uses the next fallback
  layer or speaks an explicit polite refusal. The robot never
  crashes silently during the demo.

## 1.5  Why this design fits the rubric

The brief asks for *"well-thought-out design that serves some
specific tasks well. Focus on functionality and usefulness
instead of complexity."* Heal-O makes that trade explicit:

- Standard, well-understood techniques (Haar, MobileNetV2 transfer
  learning, Vosk, llama3.1) rather than custom novel models.
- Single-purpose nodes that each do one thing well; orchestration
  lives in `dialog_node`, mirroring the proven structure of
  `chef_robot_assistant` (a prior submission for the related
  WQF7010 course at the same university).
- Safety wrappers and fallback chains everywhere so the demo never
  dead-ends, even when one dependency fails.

---

**Visual aids to add to the final PDF:**
- 📸 Photograph of the robot + dev setup (replaces the
  physical-layout ASCII art)
- 📊 Cleaner block diagram of the ROS architecture, drawn in
  draw.io / PowerPoint (replaces the ASCII diagram above)
- 📸 1–2 photos of a test scenario in action (e.g. burn-check
  with image held up)
