"""Image classifier: loads fine-tuned MobileNetV2 and predicts a material class."""
import io
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from app.labels import CLASSES

# Copy the best run here after evaluation, or point MODEL_WEIGHTS at it
WEIGHTS_PATH = os.getenv("MODEL_WEIGHTS", "weights/best_model.pt")

_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_model = None


def build_model() -> nn.Module:
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model


def load_model() -> nn.Module:
    global _model
    if _model is None:
        _model = build_model()
        _model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
        _model.eval()
    return _model


@torch.no_grad()
def predict(image_bytes: bytes):
    """Return (label, confidence, {class: probability})."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    x = _transform(image).unsqueeze(0)
    probs = torch.softmax(load_model()(x), dim=1)[0]
    idx = int(probs.argmax())
    return CLASSES[idx], float(probs[idx]), {c: float(p) for c, p in zip(CLASSES, probs)}
