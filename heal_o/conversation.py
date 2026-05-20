"""
conversation.py
Heal-O follow-up dialog (Phase 3).

After the burn-check speaks its result, run a short multi-turn
conversation: ask the user if they have questions, listen with STT,
send the question + classification context to the LLM, speak the
reply, and loop until the user ends it (or hits the turn cap).

Safety: same rules as burn_responses.py apply -- the LLM is told to
recommend a medical professional, stay short, never diagnose, and the
output is validated before speaking. Failed validation -> a safe
fallback line.
"""

import re

from heal_o import audio, llm
from heal_o.burn_responses import _validate, _FORBIDDEN_PHRASES  # reuse

MAX_TURNS = 3
END_PHRASES = (
    "bye", "goodbye", "no thanks", "no thank you", "nothing", "no",
    "that is all", "that's all", "thank you", "thanks", "i'm good",
    "im good", "i am good", "stop",
)

_SYSTEM_PROMPT = (
    "You are Heal-O, a friendly health-companion robot speaking with a "
    "student who has just shown you their skin for a burn check. You "
    "already gave them an initial assessment. The student is now asking "
    "you follow-up questions.\n"
    "\n"
    "Strict rules you MUST follow on every answer:\n"
    "1. Keep replies SHORT -- 1 to 3 sentences, under 60 words.\n"
    "2. Always recommend the student see a medical professional (or "
    "doctor or nurse) for confirmation or treatment.\n"
    "3. Use cautious language: 'possible', 'might', 'looks like'. Never "
    "give a definitive diagnosis.\n"
    "4. Do NOT prescribe specific medicines, dosages, or strong "
    "treatments. General first-aid only (cool water, do not pop "
    "blisters, keep clean).\n"
    "5. If the question is outside burns/first-aid (e.g. unrelated "
    "medical conditions, mental health, legal questions), say you are "
    "not the right helper and direct them to a medical professional.\n"
    "6. Speak warmly and directly to the student using 'you'.\n"
    "7. Output ONLY the spoken reply. No preamble, no bullet points, no "
    "quotation marks."
)

_FALLBACK_REPLY = (
    "I am not the right one to answer that. Please ask a medical "
    "professional for help."
)


def _looks_like_end(text):
    """Detect that the user wants to end the conversation."""
    if not text:
        return False
    lc = text.strip().lower()
    # Very short response that is just an end phrase
    if lc in END_PHRASES:
        return True
    # End phrase plus a short tail (e.g. "no thanks heal-o")
    for end in END_PHRASES:
        if lc.startswith(end + " ") or lc.endswith(" " + end):
            return True
    return False


def _word_count(s):
    return len(re.findall(r"\b[\w'-]+\b", s))


def _validate_followup(text):
    """Same shape as burn_responses._validate but with no degree_3 urgency
    requirement (this is conversational follow-up, not the initial result)."""
    if not text:
        return False
    lc = text.lower()
    if not re.search(r"\b(medical professional|doctor|professional|nurse)\b",
                     lc):
        return False
    n = _word_count(text)
    if n < 5 or n > 90:
        return False
    if any(p in lc for p in _FORBIDDEN_PHRASES):
        return False
    return True


def run_followup(label, confidence, base_script, speak_fn):
    """
    Ask the user if they have questions and handle up to MAX_TURNS of
    Q&A. Returns when the user ends it, hits the turn cap, or STT
    becomes unavailable.
    """
    if not audio.is_available():
        # No STT -> politely close out instead of awkwardly hanging.
        speak_fn("If you have questions, please ask a medical professional. "
                 "Take care.")
        return
    if not llm.is_available():
        speak_fn("Take care, and please see a medical professional if you "
                 "are worried.")
        return

    history = [
        {"role": "user",
         "content": (
             f"(Context: the classifier just predicted '{label}' with "
             f"{confidence*100:.0f}% confidence. The student already heard "
             f"this initial response: \"{base_script}\")"
         )},
        {"role": "assistant",
         "content": base_script},
    ]

    speak_fn("Do you have any questions about this?")

    for turn in range(MAX_TURNS):
        user_text = audio.listen_once()
        if not user_text:
            speak_fn("Okay. Take care, and see a medical professional if "
                     "anything changes.")
            return

        print(f"[conversation] User said: {user_text!r}")

        if _looks_like_end(user_text):
            speak_fn("Okay, take care. Remember to see a medical "
                     "professional if you are worried.")
            return

        history.append({"role": "user", "content": user_text})
        reply = llm.chat(history, system=_SYSTEM_PROMPT)
        if reply:
            reply = reply.strip().strip('"').strip("'").strip()

        if not reply or not _validate_followup(reply):
            print("[conversation] Reply missing or failed validation; "
                  "using fallback.")
            speak_fn(_FALLBACK_REPLY)
            history.append({"role": "assistant", "content": _FALLBACK_REPLY})
        else:
            speak_fn(reply)
            history.append({"role": "assistant", "content": reply})

        # Soft prompt for another turn (skipped after the last allowed turn).
        if turn < MAX_TURNS - 1:
            speak_fn("Anything else?")

    speak_fn("Take care, and remember to see a medical professional if "
             "you are worried.")
