# Presence.msg
# Result of one face-detection pass on the most recent camera frame.
# Published by vision_node at PRESENCE_POLL_SEC cadence.
#
# state values:
#   "no_face"  -- nobody in frame
#   "stranger" -- face visible but not a recognised user
#   "anyone"   -- face visible, recognition not in use
#   <name>     -- name of the matched enrolled user (e.g. "farhan")
string state

# How many faces the Haar detector saw in this frame (may be > 1).
int32 face_count

# Wall-clock stamp from when the frame was processed.
time stamp
