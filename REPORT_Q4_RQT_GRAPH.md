# Q4 — rqt_graph Visualisation

The rqt_graph plugin renders the live ROS computation graph of all
running nodes and the topics they publish or subscribe to. For
Heal-O, the graph makes the cooperating-nodes architecture visible
at a glance.

## How to capture the graph

```bash
# Terminal 1 — full Heal-O stack
roslaunch heal_o_ros foundation.launch

# Terminal 2 — rqt_graph (after sourcing the workspace)
source ~/Downloads/heal_o_1/heal_o/catkin_ws/devel/setup.bash
rqt_graph
```

In the rqt_graph window:
1. Top-left dropdown: select **"Nodes/Topics (all)"**.
2. Uncheck **"Hide Debug"** and **"Hide Dead sinks"** so every node
   is visible even if it is currently idle.
3. Press the refresh button (circular arrow icon).

📸 **Screenshot 12 (from Q5 manual)**: paste the rqt_graph window
contents here.

## What the graph should show

Seven nodes (ellipses), five topics (rectangles), three services
(not drawn by rqt_graph — services are listed via `rosservice list`):

```
                  /heal_o/image_raw          /heal_o/presence
   ┌─────────────┐  (sensor_msgs   ┌──────────────┐ (heal_o_ros  ┌───────────────┐
   │ camera_node ├────/Image)─────▶│  vision_node ├─/Presence)──▶│  dialog_node  │
   └─────────────┘                 └──────────────┘              └───────┬───────┘
                                                                         │
                                       /heal_o/wake (std_msgs/Empty)     │
   ┌─────────────┐ ────────────────────────────────────────────────────▶ │
   │   stt_node  │                                                       │
   └─────────────┘                  /heal_o/transcript        ┌────────────────┐
           │                        (std_msgs/String)         │  intent_node   │
           └─────────────────────────────────────────────────▶│                │
                                                              └────────┬───────┘
                                                                       │
                                  /heal_o/intent (heal_o_ros/Intent)   │
                                                                       ▼
                                                              ┌────────────────┐
                                                              │  dialog_node   │
                                                              └────────────────┘

   Services (request/response — not rendered as edges by rqt_graph,
   but visible in `rosservice list`):
       /speak_text       served by tts_node       called by dialog_node
       /llm_query        served by llm_node       called by dialog_node
       /classify_burn    served by vision_node    called by dialog_node
```

## Node-topic relationships explained

The graph shows three logical pipelines that feed into `dialog_node`
(the orchestrator):

**Pipeline 1 — Vision (continuous):**
`camera_node` reads the USB webcam at 10 Hz and publishes each frame
as `sensor_msgs/Image` on `/heal_o/image_raw`. `vision_node`
subscribes to that topic, runs Haar face detection on every frame,
and at a slower 2 Hz publishes the result as a `Presence` custom
message on `/heal_o/presence`. `dialog_node` subscribes to
`/heal_o/presence` so the robot knows when the user is in front of
the camera and which user it is.

**Pipeline 2 — Speech recognition (event-driven):**
`stt_node` continuously listens to the microphone with Vosk. When
the wake word "Heal-O" is detected it publishes a single
`std_msgs/Empty` message on `/heal_o/wake`, then captures the
following command and publishes its transcription as
`std_msgs/String` on `/heal_o/transcript`. `intent_node` subscribes
to `/heal_o/transcript`, classifies the command into one of seven
intents (CAMERA, QUESTION, SLEEP, REMEMBER, SCHEDULE, FORGET,
RESUME) and republishes it as a `heal_o_ros/Intent` custom message
on `/heal_o/intent`. `dialog_node` subscribes to both `/heal_o/wake`
(for prompt acknowledgement) and `/heal_o/intent` (for dispatch).

**Pipeline 3 — Reactive services (request-response):**
When `dialog_node` needs to speak, it calls the `/speak_text`
service provided by `tts_node`. For follow-up answers it calls
`/llm_query` on `llm_node` which proxies to a local Ollama
`llama3.1:8b` instance. For the burn-check CAMERA intent it calls
`/classify_burn` on `vision_node`, which runs the MobileNetV2
classifier on the most recent cached camera frame. Each service
returns a success flag plus the actual payload (spoken text, LLM
reply, classification label + probabilities) so `dialog_node` can
fall back to a polite default if any subsystem is unavailable.

## Why this architecture matches the rubric

The rubric (Q3) asks for "topics, publishers, subscribers, or
advanced ones such as services, action servers, and messages". The
Heal-O graph demonstrates:

- **5 topics** with publisher/subscriber pairs
  (`/heal_o/image_raw`, `/heal_o/presence`, `/heal_o/wake`,
  `/heal_o/transcript`, `/heal_o/intent`).
- **3 services** for request-response interactions
  (`/speak_text`, `/llm_query`, `/classify_burn`).
- **2 custom messages** (`Presence`, `Intent`) and **3 custom services**
  (`Speak`, `LLMQuery`, `ClassifyBurn`) — covers the "messages" and
  "advanced" requirements in the rubric.
