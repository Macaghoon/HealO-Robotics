# Intent.msg
# Classification of one voice command after STT + intent_node parse.
# Published by intent_node on /heal_o/intent.
#
# name values (mirror heal_o.robot.parse_intent):
#   "SLEEP" "REMEMBER" "SCHEDULE" "FORGET" "RESUME"
#   "CAMERA" "QUESTION" "UNKNOWN"
string name

# Raw transcript from STT, kept so handlers can re-parse / quote it.
string command

# Wall-clock stamp from when the transcript was classified.
time stamp
