# heal_o_ros

ROS Noetic package that exposes the Heal-O health-companion robot as a
set of cooperating ROS nodes. Built for the WID3010 *Autonomous Robots*
alternative assessment, University of Malaya, Semester II 2025/2026.

The underlying Heal-O Python application (camera, MobileNetV2 burn
classifier, Vosk STT, Ollama LLM, Piper/espeak TTS, face presence,
intent dispatch) lives in `../heal_o/`. This package wraps it as ROS
nodes so the full pipeline can run on the Jupiter Robot 2 platform
and any reviewer can inspect/run individual APIs from a terminal.

## Prerequisites

| Component | Version |
|---|---|
| OS | Ubuntu 20.04 LTS |
| ROS distribution | Noetic |
| Python | 3.8 (system, the one rospy uses) |
| Camera | Logitech C270 or any V4L2 device |
| Microphone | Default ALSA mic |
| Local LLM | Ollama running on `localhost:11434` with `llama3.1:8b` |

System packages used (already installed via ROS Noetic desktop-full):
`rospy`, `cv_bridge`, `sensor_msgs`, `std_msgs`, `message_generation`,
`message_runtime`.

Python packages used by the nodes
(install for `/usr/bin/python3` if missing):
- `opencv-python` (`cv2`) — camera + Haar face detection
- `numpy`
- `vosk`, `sounddevice` — STT
- `requests` (stdlib `urllib` actually) — LLM HTTP

Optional (nodes degrade gracefully if absent):
- `piper-tts` — neural voice; falls back to `pyttsx3` → `espeak-ng` → print
- `face_recognition` + dlib weights — falls back to "anyone" presence

## Build

This package is designed to be built in an isolated workspace
(`../catkin_ws/`) so it does not interact with any other catkin
workspace on the machine.

```bash
cd /home/mustar/Downloads/heal_o_1/heal_o
mkdir -p catkin_ws/src
ln -snf $PWD/heal_o_ros catkin_ws/src/heal_o_ros

source /opt/ros/noetic/setup.bash
cd catkin_ws
catkin_make
source devel/setup.bash
```

After `catkin_make` succeeds you should be able to find the package
and inspect the generated message types:

```bash
rospack find heal_o_ros
rosmsg show heal_o_ros/Presence
rosmsg show heal_o_ros/Intent
rossrv show heal_o_ros/Speak
rossrv show heal_o_ros/LLMQuery
rossrv show heal_o_ros/ClassifyBurn
```

## Nodes — ROS API summary

| Node | Subscribes | Publishes | Services provided |
|---|---|---|---|
| `camera_node` | — | `/heal_o/image_raw` (sensor_msgs/Image) | — |
| `vision_node` | `/heal_o/image_raw` | `/heal_o/presence` (Presence) | `classify_burn` (ClassifyBurn) |
| `stt_node` | — | `/heal_o/wake` (std_msgs/Empty), `/heal_o/transcript` (std_msgs/String) | — |
| `intent_node` | `/heal_o/transcript` | `/heal_o/intent` (Intent) | — |
| `dialog_node` | `/heal_o/wake`, `/heal_o/intent`, `/heal_o/presence` | — | — (client of speak_text, llm_query, classify_burn) |
| `tts_node` | — | — | `speak_text` (Speak) |
| `llm_node` | — | — | `llm_query` (LLMQuery) |

Custom message types:

```
Presence.msg       state(string)  face_count(int32)  stamp(time)
Intent.msg         name(string)   command(string)    stamp(time)
```

Custom service types:

```
Speak.srv          text → success, message
LLMQuery.srv       prompt, system, temperature, max_tokens → success, reply, message
ClassifyBurn.srv   image, use_latest_frame → success, label, confidence, per-class probs, message
```

## Launching

### Full stack

```bash
roslaunch heal_o_ros foundation.launch
```

Then say "Heal-O ... what is a second degree burn?" or "Heal-O ...
see this" while holding a burn image in front of the camera.

Useful overrides:

```bash
roslaunch heal_o_ros foundation.launch video_device:=0 fps:=5
```

### On the Jupiter Robot 2

```bash
roslaunch heal_o_ros foundation_jupiter.launch
```

See the **Integration with the Jupiter Robot 2 platform** section
below for details.

### Unit-testing one node at a time

The brief (Q3) asks for unit testing each ROS API. Use the per-node
launch files for that:

```bash
roslaunch heal_o_ros camera_only.launch     # camera publisher only
roslaunch heal_o_ros vision_only.launch     # camera + vision
roslaunch heal_o_ros stt_only.launch        # stt + intent (no audio out)
roslaunch heal_o_ros dialog_only.launch     # dialog + tts + llm (no mic in)
```

Each per-node launch file has commented usage at the top of the file
showing the exact `rostopic`/`rosservice` commands that prove the API
works.

## Verifying each ROS API manually

After `roslaunch heal_o_ros foundation.launch` is running:

```bash
# 1) Topics list
rostopic list                              # should show /heal_o/*

# 2) Image stream
rostopic hz /heal_o/image_raw              # should be ~10 Hz
rosrun image_view image_view image:=/heal_o/image_raw

# 3) Presence stream
rostopic echo /heal_o/presence
# Walk in front of the camera; state changes
# no_face -> stranger / anyone / <enrolled-name>

# 4) Wake + transcript
rostopic echo /heal_o/wake                 # one Empty per wake word
rostopic echo /heal_o/transcript           # one String per command

# 5) Intent classification
rostopic echo /heal_o/intent
# Or simulate:
rostopic pub -1 /heal_o/transcript std_msgs/String "data: 'see this burn'"

# 6) Services
rosservice list                            # speak_text, llm_query, classify_burn
rosservice call /heal_o/speak_text "text: 'hello'"
rosservice call /heal_o/llm_query "prompt: 'what is a burn' system: ''
                            temperature: 0.5 max_tokens: 100"
rosservice call /heal_o/classify_burn "image: {} use_latest_frame: true"
```

## rqt_graph (Q4)

With the foundation launched, in another terminal:

```bash
rqt_graph
```

Set the namespace dropdown to `/` and uncheck "Hide Debug" to see
all `/heal_o/*` topics and the running nodes. Expected graph shape:

```
camera_node ──/heal_o/image_raw──▶ vision_node ──/heal_o/presence──▶ dialog_node
                                                                       │
   stt_node ──/heal_o/wake──────────────────────────────────────────▶  │
            └──/heal_o/transcript──▶ intent_node ──/heal_o/intent───▶  │
                                                                       │
        tts_node (speak_text srv) ◀────────────────────────────────────┤
        llm_node (llm_query srv) ◀─────────────────────────────────────┘
        vision_node (classify_burn srv) ◀──────────────────────────────┘
```

## Integration with the Jupiter Robot 2 platform

The target deployment hardware is the **Jupiter Robot 2 (pro)**.
The `jupiterobot2_*` packages already installed in the user's
`~/catkin_ws` provide drivers for the robot's wheels, IMU, LIDAR,
camera, and (optionally) iFLYTEK voice. Heal-O cooperates with
them rather than duplicating their work.

Packages identified as relevant to Heal-O (per Q3 of the brief):

| Jupiter package | What Heal-O uses from it |
|---|---|
| `jupiterobot2_bringup` | Robot base + USB camera driver. Publishes `/usb_cam/image_raw`, which Heal-O's `vision_node` consumes when running on the robot. |
| `jupiterobot2_vision_mediapipe` | Optional alternative for face detection (Heal-O currently uses Haar + dlib `face_recognition`). |
| `jupiterobot2_voice_xf` | Optional alternative STT/TTS via iFLYTEK (Heal-O currently uses Vosk + Piper for offline operation). |
| `jupiterobot2_head` | (Future) head movement and expression. Could subscribe to `/heal_o/intent` or `/heal_o/presence` to animate during dialog. |
| `jupiterobot2_msgs` | Custom Jupiter message types. Used indirectly via the bringup chain. |

### Running on the robot

```bash
roslaunch heal_o_ros foundation_jupiter.launch
```

This launches:
1. `jupiterobot2_bringup` (Jupiter base + camera + LIDAR)
2. All six Heal-O nodes (vision, stt, intent, dialog, tts, llm) in
   the `/heal_o` namespace, with `vision_node` remapped to subscribe
   to `/usb_cam/image_raw` instead of `/heal_o/image_raw`.

Heal-O's own `camera_node` is intentionally NOT started in this
mode -- the Jupiter driver owns the device.

### Running on the laptop (development)

```bash
roslaunch heal_o_ros foundation.launch
```

This launches the seven nodes plus `camera_node` (which opens
`/dev/video2` directly via OpenCV). Useful when no robot is
available.

## Coexisting with another catkin workspace

This package was developed inside an isolated workspace under the
heal_o repo so it never touches the developer's `~/catkin_ws`. Sourcing
order matters when both are present:

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash                                    # other projects
source /home/mustar/Downloads/heal_o_1/heal_o/catkin_ws/devel/setup.bash  # heal_o_ros (wins)
```

The last `setup.bash` sourced has highest priority. Open a fresh
terminal to revert.
