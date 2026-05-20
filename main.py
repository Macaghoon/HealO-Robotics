"""
main.py
Heal-O entry point.

Done so far:
  - Week 1 Day 2: Heal-O speaks (speech.py)
  - Camera: presence detection + image capture (camera.py)

This main shows how the modules connect, matching the architecture
(section 3): camera -> presence -> greeting, and camera -> capture.

Run:  python3 main.py
"""

from heal_o.speech import speak
from heal_o.camera import camera
from heal_o import burn_classifier, burn_responses, llm
from heal_o.live_burn import run_live_burn_check, _has_display


def greeting():
    """
    Section 6.1 greeting flow:
    - If the camera sees a user, greet as 'welcome back'.
    - If no camera / no one detected, greet at startup instead.
    The wording is fixed for now; Week 1 Day 3 makes the LLM phrase it.
    """
    if camera.detect_presence():
        speak("Welcome back. I am happy to see you.")
    else:
        speak("Hi, I am Heal-O. I am here to help you take care of your health today.")


def demo_reminder():
    # Placeholder. Week 2 builds the real reminder scheduler.
    speak("It is time to drink some water. "
          "A small glass now would be good for your health.")


def demo_burn_capture():
    """
    Section 4.3 / 5.5 flow: live camera mode -- continuous classification
    with an on-screen overlay until a stable confident prediction is reached,
    then Heal-O speaks the matching script (burn_responses.py).

    Falls back to single-image capture when there is no display or no camera
    (e.g. running over plain SSH, or the demo machine has no webcam).
    """
    speak("Let me have a look. Hold the area in front of the camera.")

    if camera.available and _has_display():
        label, conf = run_live_burn_check(speak_fn=speak)
        if label is None:
            speak("I could not finish the check this time. "
                  "Please ask a medical professional to take a look.")
        return

    # Fallback: no display or no camera -> old single-frame path.
    image_path = camera.capture_image()
    if not image_path:
        speak("I could not get an image. "
              "Please make sure the camera is connected.")
        return

    result = burn_classifier.classify(image_path)
    if result is None:
        speak("I cannot run the burn check right now. "
              "Please ask a medical professional to take a look.")
        return

    print(f"[main] Burn result: {result['label']} "
          f"({result['confidence']*100:.1f}%)")
    for lab, p in result["probabilities"].items():
        print(f"  {lab:12s} {p*100:5.1f}%")
    speak(burn_responses.respond(result["label"], result["confidence"],
                                 use_llm=True))


def main():
    print("Starting Heal-O (speech + camera + LLM stage)\n")
    # Pre-load the LLM into RAM so the first burn response isn't laggy.
    # Silently skipped if Ollama isn't running -- responses then use the
    # static safe scripts.
    if llm.is_available():
        llm.warm_up()
    else:
        print("[main] Ollama not reachable -- responses will use static "
              "scripts.")
    greeting()
    demo_reminder()
    demo_burn_capture()
    print("\nHeal-O finished the demo.")


if __name__ == "__main__":
    main()
