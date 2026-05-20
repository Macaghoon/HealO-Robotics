"""
burn_responses.py
Spoken scripts for each burn-classifier outcome.

Two modes:
  - Static (always-available fallback): one of the four pre-written
    safe scripts, or a low-confidence cautious script.
  - LLM (Phase 2, opt-in via use_llm=True): ask the local Ollama model
    to rephrase the static script for variety, while preserving the
    safety meaning. Output is validated against the section 4.5 rules;
    if it fails, we silently fall back to the static script. The user
    can never hear unvalidated output.

All scripts follow project section 4.5: use "possible", recommend a
medical professional, keep short, never sound certain.
"""

import re

from heal_o import llm

LOW_CONFIDENCE = 0.6

_SCRIPTS = {
    "no_burn": (
        "I do not see any signs of a burn. The skin looks okay from here. "
        "If something still feels wrong, please ask a medical professional "
        "to take a look."
    ),
    "degree_1": (
        "This looks like a possible first-degree burn. You can run cool "
        "water over it for about ten minutes. Please have an adult or a "
        "medical professional check it to be sure."
    ),
    "degree_2": (
        "This looks like a possible second-degree burn. There may be "
        "blistering. Please do not pop the blisters, and have a medical "
        "professional look at it as soon as possible."
    ),
    "degree_3": (
        "This may be a serious burn. Please call for emergency help right "
        "now. Do not put anything on the burn, and keep the area still "
        "until help arrives."
    ),
}

_LOW_CONFIDENCE_SCRIPT = (
    "I am not very sure what I am seeing. Please have a medical "
    "professional look at it to be safe."
)

# System prompt enforcing the safety rules. The LLM only ever rephrases
# an already-safe script -- it does NOT generate medical content from
# scratch. That keeps the trust envelope small.
_SYSTEM_PROMPT = (
    "You are Heal-O, a friendly health-companion robot speaking aloud "
    "to a student. You will rephrase a short safety script so it sounds "
    "warm and natural, while keeping ALL of its safety meaning.\n"
    "\n"
    "Strict rules you MUST follow:\n"
    "1. Use cautious words like 'possible', 'looks like', or 'might be'. "
    "Never sound certain about a diagnosis.\n"
    "2. Always include the phrase 'medical professional' (or 'doctor' "
    "if it fits more naturally).\n"
    "3. Keep the response between 2 and 3 sentences, roughly 25 to 60 "
    "words.\n"
    "4. Never prescribe a specific medicine or dosage.\n"
    "5. If the original script mentions emergency or urgency, keep that "
    "urgency in your rephrase.\n"
    "6. Speak to the user with 'you'. Do not introduce yourself again.\n"
    "7. Output ONLY the rephrased message. No preamble, no bullet "
    "points, no quotation marks, no 'Here is a rephrased version:'."
)

_FORBIDDEN_PHRASES = (
    "i diagnose", "definitely", "guaranteed", "100%", "for sure",
    "no need to see", "you do not need", "you don't need",
    "take ibuprofen", "take acetaminophen", "take paracetamol",
    "take aspirin",
)


def _word_count(s):
    return len(re.findall(r"\b[\w'-]+\b", s))


def _validate(text, label):
    """Return True only if the rephrased text is safe to speak."""
    if not text or not isinstance(text, str):
        return False
    lc = text.lower()
    # 1) Must reference a professional / doctor.
    if not re.search(r"\b(medical professional|doctor|professional|nurse)\b",
                     lc):
        return False
    # 2) Length sanity.
    n = _word_count(text)
    if n < 15 or n > 90:
        return False
    # 3) No over-claiming / unsafe phrases.
    if any(p in lc for p in _FORBIDDEN_PHRASES):
        return False
    # 4) For the urgent third-degree case, urgency must survive.
    if label == "degree_3":
        if not re.search(
            r"\b(emergency|call|right now|immediately|urgent|999|911)\b",
            lc,
        ):
            return False
    return True


def _llm_rephrase(static_script, label):
    """Ask Ollama to rephrase. Returns validated text or None."""
    label_pretty = label.replace("_", " ")
    prompt = (
        f"Original safety script for a '{label_pretty}' result:\n\n"
        f"{static_script}\n\n"
        "Rephrased version:"
    )
    reply = llm.generate(prompt, system=_SYSTEM_PROMPT)
    if reply is None:
        return None
    # Strip any wrapping quotes the model might add despite the prompt.
    reply = reply.strip().strip('"').strip("'").strip()
    if not _validate(reply, label):
        print("[responses] LLM output failed safety validation; "
              "using static script.")
        return None
    return reply


def respond(label, confidence, use_llm=False):
    """
    Pick a spoken script for the classifier's result.

    use_llm=True asks the local LLM to rephrase the static script for
    variety. On any failure (LLM unreachable, timeout, output fails
    validation) we silently fall back to the static safe script.
    """
    if confidence < LOW_CONFIDENCE:
        base = _LOW_CONFIDENCE_SCRIPT
        label_for_llm = "low_confidence"
    else:
        base = _SCRIPTS.get(label, _LOW_CONFIDENCE_SCRIPT)
        label_for_llm = label

    if use_llm and llm.is_available():
        rephrased = _llm_rephrase(base, label_for_llm)
        if rephrased:
            return rephrased
    return base
