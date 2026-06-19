#!/usr/bin/env python3
"""
llm_node.py
Heal-O local LLM service.

Wraps the heal_o.llm Ollama HTTP client (llama3.1:8b on localhost
:11434) as a blocking ROS service. Callers (dialog_node, intent
handlers) provide a prompt + optional system message and receive
the model's reply.

Why a service: LLM inference is request/response, ~5-15 s on CPU.
Topics would force the caller into pub/sub bookkeeping for what is
inherently a synchronous Q&A. Services match the semantics.

Falls back gracefully:
  - Ollama unreachable    -> success=false, message explains
  - Empty / timeout reply -> success=false, message explains
  - The caller decides whether to speak a static fallback (see
    heal_o/conversation.py for the validate-and-fallback pattern).

ROS API:
  Services:
    llm_query             (heal_o_ros/LLMQuery)

When launched via foundation.launch the service resolves to
  /heal_o/llm_query  (the launch wraps every node in <group ns="heal_o">).
When the node is run standalone with rosrun it stays at /llm_query.

Example (full stack):
  $ roslaunch heal_o_ros foundation.launch
  $ rosservice call /heal_o/llm_query \
      "prompt: 'what is a second degree burn?' \
       system: '' temperature: 0.5 max_tokens: 150"
"""

import os
import sys

import rospy

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from heal_o import llm as heal_o_llm
from heal_o_ros.srv import LLMQuery, LLMQueryResponse


NODE_NAME = "llm_node"
SERVICE = "llm_query"


class LLMNode(object):
    def __init__(self):
        rospy.init_node(NODE_NAME)
        rospy.Service(SERVICE, LLMQuery, self._handle_query)

        if heal_o_llm.is_available():
            rospy.loginfo("%s ready: Ollama reachable; model=%s",
                          NODE_NAME, heal_o_llm.DEFAULT_MODEL)
            # Warm up so the first real query isn't laggy. The warm_up
            # call itself blocks for ~30 s on first model load -- run
            # it in the foreground so dialog_node knows when llm_query
            # is responsive.
            try:
                heal_o_llm.warm_up()
            except Exception as e:
                rospy.logwarn("llm warm_up failed: %s", e)
        else:
            rospy.logwarn(
                "%s: Ollama NOT reachable at %s; queries will fail until "
                "you run `ollama serve`",
                NODE_NAME, heal_o_llm.OLLAMA_BASE,
            )

    def _handle_query(self, request):
        resp = LLMQueryResponse()
        prompt = (request.prompt or "").strip()
        if not prompt:
            resp.success = False
            resp.message = "empty prompt"
            return resp

        # Service field defaults to 0 in proto3-style numeric fields;
        # treat 0/negative max_tokens as "use the library default".
        max_tokens = int(request.max_tokens) if request.max_tokens > 0 \
            else 200
        temperature = float(request.temperature) \
            if request.temperature > 0 else 0.5
        system = request.system or None

        try:
            reply = heal_o_llm.generate(
                prompt, system=system,
                temperature=temperature, max_tokens=max_tokens,
            )
        except Exception as e:
            resp.success = False
            resp.message = "llm.generate raised: {0}".format(e)
            return resp

        if reply is None:
            resp.success = False
            resp.message = "llm returned None (unreachable / timeout)"
            return resp

        resp.success = True
        resp.reply = reply.strip()
        resp.message = "ok"
        return resp


def main():
    LLMNode()
    rospy.spin()


if __name__ == "__main__":
    main()
