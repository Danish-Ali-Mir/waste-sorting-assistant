"""Single source of truth for class names and the recyclable vs general-trash mapping."""

# Alphabetical order, matching torchvision's ImageFolder class indices
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# The binary task is derived from the six TrashNet labels:
# five material classes are recyclable, "trash" is general trash.
RECYCLABLE_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic")
GENERAL_TRASH_CLASS = "trash"


def to_category(label: str) -> str:
    """Map a six-class label to 'recyclable' or 'general_trash'."""
    return "recyclable" if label in RECYCLABLE_CLASSES else "general_trash"


def recyclable_probability(probs: dict) -> float:
    """P(recyclable) = sum of the five recyclable class probabilities."""
    return float(sum(probs[c] for c in RECYCLABLE_CLASSES))
