"""
calibrate_classifier.py
Verify the burn-classifier's label order on an image of KNOWN class.

The class names were not saved with the model -- LABELS in
heal_o/burn_classifier.py is a best-guess alphabetical order. Run this
script with an image whose true class you already know: whichever index
gets the highest probability tells you what that index actually means.

Examples:
    # If you have a clearly unburned hand image:
    python3 scripts/calibrate_classifier.py path/to/known_no_burn.jpg
    # If 'degree_3' lights up at 95%, the trained model's class 2 is
    # really 'no_burn', and you should reorder LABELS.

If your top prediction's label already matches the true class of the
image, the current LABELS order is correct -- nothing to change.
"""

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from heal_o.burn_classifier import classify, LABELS

if len(sys.argv) < 2:
    print("Usage: python3 scripts/calibrate_classifier.py <image_path>")
    print()
    print("Tip: use an image whose true class you KNOW.")
    sys.exit(1)

image_path = sys.argv[1]
if not os.path.isfile(image_path):
    print(f"Image not found: {image_path}")
    sys.exit(1)

print(f"Classifying: {image_path}")
print(f"Current LABELS order: {LABELS}")
print()

result = classify(image_path)
if result is None:
    print("Classification failed (see messages above).")
    sys.exit(1)

print(f"Top prediction: {result['label']}  ({result['confidence']*100:.1f}%)\n")
print("All probabilities (current LABELS order):")
for label, p in result["probabilities"].items():
    bar = "#" * int(p * 40)
    print(f"  {label:10s}  {p*100:5.1f}%  {bar}")
print()
print("If the top prediction doesn't match the TRUE class of this image,")
print("reorder LABELS in heal_o/burn_classifier.py to match what you see.")
