"""Shared class IDs and visualization colors.

Classes:
    0 = background
    1 = scalp   (visible/exposed scalp skin only)
    2 = hair    (all visible hair fibers combined)

Colors:
    SCALP = GREEN
    HAIR  = BLUE
"""

NUM_CLASSES = 3
CLASS_BACKGROUND = 0
CLASS_SCALP = 1
CLASS_HAIR = 2

CLASS_NAMES = {
    CLASS_BACKGROUND: "background",
    CLASS_SCALP: "scalp",
    CLASS_HAIR: "hair",
}

# RGB for HTML/Pillow overlays
SCALP_COLOR_RGB = (5, 150, 105)  # #059669
HAIR_COLOR_RGB = (37, 99, 235)  # #2563EB

# OpenCV uses BGR
SCALP_COLOR_BGR = (105, 150, 5)
HAIR_COLOR_BGR = (235, 99, 37)

INFERENCE_SIZE = 512
ENCODER_NAME = "resnet18"
