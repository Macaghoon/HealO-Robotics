cmake_minimum_required(VERSION 3.0.2)
project(heal_o_ros)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  message_generation
  rospy
  sensor_msgs
  std_msgs
)

# Custom messages used on Heal-O topics.
add_message_files(
  FILES
  Presence.msg
  Intent.msg
)

# Custom services for blocking request/response calls (TTS, LLM, classifier).
add_service_files(
  FILES
  Speak.srv
  LLMQuery.srv
  ClassifyBurn.srv
  EnrollFace.srv
  CaptureSpeech.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS
    cv_bridge
    message_runtime
    rospy
    sensor_msgs
    std_msgs
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

# Mark Python node scripts as executable installation targets.
catkin_install_python(PROGRAMS
  scripts/camera_node.py
  scripts/vision_node.py
  scripts/stt_node.py
  scripts/intent_node.py
  scripts/dialog_node.py
  scripts/tts_node.py
  scripts/llm_node.py
  scripts/preview_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
