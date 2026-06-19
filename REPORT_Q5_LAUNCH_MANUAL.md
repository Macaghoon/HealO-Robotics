# Q5 — Launch Manual

Step-by-step guide for running the Heal-O ROS application. Each step
shows the terminal command and the expected on-screen result.
**Take a screenshot at the points marked 📸 and paste them into the
final report alongside this text.**

---

## Prerequisite check (do once)

```bash
# 1.  Hardware + system
lsb_release -d                                 # Ubuntu 20.04.x
rosversion -d                                  # noetic
which roscore                                  # /opt/ros/noetic/bin/roscore

# 2.  Plug in the Logitech C270 USB camera
v4l2-ctl --list-devices                        # shows /dev/video2 = UVC C270

# 3.  Local LLM running
curl -s http://localhost:11434/api/version
# If not running:  ollama serve   (in another terminal)
```

📸 **Screenshot 1**: terminal showing all four checks succeeded.

---

## Step 1 — Build the workspace (once after `git clone`)

```bash
cd ~/Downloads/heal_o_1/heal_o
mkdir -p catkin_ws/src
ln -snf $PWD/heal_o_ros catkin_ws/src/heal_o_ros

source /opt/ros/noetic/setup.bash
cd catkin_ws
catkin_make
```

Expected tail of the output:

```
[100%] Built target heal_o_ros_generate_messages_py
[100%] Built target heal_o_ros_generate_messages_cpp
[100%] Built target heal_o_ros_generate_messages
```

📸 **Screenshot 2**: `catkin_make` final output showing all targets built.

---

## Step 2 — Source the workspace

```bash
source devel/setup.bash
rospack find heal_o_ros
# /home/mustar/Downloads/heal_o_1/heal_o/heal_o_ros
```

To make this automatic for every new terminal, add to `~/.bashrc`:

```bash
echo "source ~/Downloads/heal_o_1/heal_o/catkin_ws/devel/setup.bash" >> ~/.bashrc
```

📸 **Screenshot 3**: `rospack find heal_o_ros` returning the package path.

---

## Step 3 — Inspect the custom messages and services

```bash
rosmsg show heal_o_ros/Presence
rosmsg show heal_o_ros/Intent
rossrv show heal_o_ros/Speak
rossrv show heal_o_ros/LLMQuery
rossrv show heal_o_ros/ClassifyBurn
```

📸 **Screenshot 4**: terminal output showing all five custom types.

---

## Step 4 — Launch the full Heal-O stack

In Terminal A (the launcher):

```bash
roslaunch heal_o_ros foundation.launch
```

Expected log lines (each from a different node):

```
[ INFO] camera_node publishing 640x480 @ 10.0 Hz from device 2 to /heal_o/image_raw
[ INFO] vision_node: face recognition ON (enrolled: ['farhan'])
[ INFO] vision_node ready: subscribing /heal_o/image_raw, publishing /heal_o/presence @ 2.0 Hz, service classify_burn
[ INFO] stt_node loading Vosk from .../vosk-model-en-us-0.22
[ INFO] stt_node Vosk loaded
[ INFO] llm_node ready: Ollama reachable; model=llama3.1:8b
[ INFO] tts_node ready: speak_text
[ INFO] intent_node ready: /heal_o/transcript -> parse_intent -> /heal_o/intent
[ INFO] dialog_node ready
```

You should also hear "Hi, I am Heal-O. Call me when you need me."

📸 **Screenshot 5**: foundation.launch terminal with all node-ready
log lines.

---

## Step 5 — Verify each ROS API (unit testing)

Open additional terminals **after sourcing** the workspace
(`source ~/Downloads/heal_o_1/heal_o/catkin_ws/devel/setup.bash`).

### 5a. Topic list

```bash
rostopic list | grep heal_o
```

Expected:

```
/heal_o/image_raw
/heal_o/intent
/heal_o/presence
/heal_o/transcript
/heal_o/wake
```

📸 **Screenshot 6**.

### 5b. Camera publisher

```bash
rostopic hz /heal_o/image_raw
# average rate: 10.000  (matches the fps param)
rosrun image_view image_view image:=/heal_o/image_raw
```

📸 **Screenshot 7**: the image_view window showing the live camera feed.

### 5c. Presence stream

```bash
rostopic echo /heal_o/presence
```

Walk in front of the camera. The `state` field should toggle:
- `no_face` when nobody is visible
- `anyone` / `<your-enrolled-name>` / `stranger` when a face is seen

📸 **Screenshot 8**: a couple of Presence messages, one with a face
and one without.

### 5d. Wake + transcript

```bash
rostopic echo /heal_o/wake &
rostopic echo /heal_o/transcript
```

Say **"Heal-O … what is a second degree burn"**. You should see:

```
--- (one empty msg published when wake fires)
---
data: "what is a second degree burn"
```

📸 **Screenshot 9**.

### 5e. Intent classification

```bash
rostopic echo /heal_o/intent
```

Or simulate without speaking:

```bash
rostopic pub -1 /heal_o/transcript std_msgs/String "data: 'see this burn'"
# /heal_o/intent: name: 'CAMERA' command: 'see this burn'
```

📸 **Screenshot 10**.

### 5f. Services

```bash
rosservice list | grep -E "speak_text|llm_query|classify_burn"
rosservice call /speak_text "text: 'hello from heal o'"
rosservice call /llm_query "prompt: 'what is a burn?' system: ''
                            temperature: 0.5 max_tokens: 100"
rosservice call /classify_burn "image: {} use_latest_frame: true"
```

📸 **Screenshot 11**: terminal showing the three service calls and
their responses (`success: True`, plus the spoken text / LLM reply
/ classification label).

---

## Step 6 — rqt_graph (Q4)

In a separate terminal:

```bash
rqt_graph
```

In the GUI:
1. Top-left dropdown: select "Nodes/Topics (all)".
2. Uncheck "Hide Debug".
3. Refresh.

You should see 7 ellipse-shaped nodes (`/camera_node`,
`/vision_node`, `/stt_node`, `/intent_node`, `/dialog_node`,
`/tts_node`, `/llm_node`) connected by 5 rectangle-shaped topics
(`/heal_o/image_raw`, `/heal_o/presence`, `/heal_o/wake`,
`/heal_o/transcript`, `/heal_o/intent`).

📸 **Screenshot 12**: the full rqt_graph view. This is the image
required by Q4.

---

## Step 7 — Per-node unit testing

To test one node in isolation (e.g. to demonstrate that the camera
node works on its own), use one of the per-node launch files
instead of `foundation.launch`:

```bash
roslaunch heal_o_ros camera_only.launch        # camera node alone
roslaunch heal_o_ros vision_only.launch        # camera + vision
roslaunch heal_o_ros stt_only.launch           # stt + intent (mic only)
roslaunch heal_o_ros dialog_only.launch        # dialog + tts + llm (no camera/mic)
```

The header comment inside each `.launch` file lists the exact
`rostopic` / `rosservice` commands that prove the API works.

---

## Step 8 — Shutdown

```bash
# In Terminal A
Ctrl-C        # stops every node started by roslaunch
```

`roscore` shuts down automatically when the launcher exits.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `camera_node` exits with "failed to open device" | C270 is at a different `/dev/videoN` | `roslaunch heal_o_ros foundation.launch video_device:=0` (try 0, 1, 2, 4) |
| `llm_node` warns "Ollama NOT reachable" | Ollama not running | `ollama serve` in another terminal |
| `stt_node` raises ImportError on vosk | Vosk not installed for `/usr/bin/python3` | `/usr/bin/python3 -m pip install vosk sounddevice` |
| `tts_node` is silent | Piper missing AND no espeak fallback | `sudo apt install espeak-ng` |
| `rqt_graph` shows no nodes | Wrong workspace sourced | re-run `source devel/setup.bash` in the rqt terminal |
