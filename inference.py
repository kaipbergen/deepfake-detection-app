"""Model loading and inference helpers for DeepGuard AI.

Kept separate from app.py so the preprocessing/inference logic can be
unit tested without needing gradio installed.
"""
import os
import warnings

import timm
import torch
from torchvision import transforms

# Matches torchvision.datasets.ImageFolder's alphabetical class ordering
# ("fake" < "real") used when the model was trained in deepfake_model.py.
CLASS_NAMES = ["FAKE", "REAL"]

DEFAULT_WEIGHTS_PATH = os.environ.get("DEEPGUARD_WEIGHTS", "best_deepguard_vit.pth")


def build_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


def load_model(weights_path: str = DEFAULT_WEIGHTS_PATH, device: torch.device | None = None) -> torch.nn.Module:
    """Create the ViT-B/16 classifier and load trained weights if available.

    Falls back to randomly-initialized weights (with a warning) when the
    weights file is missing, so the app still starts for local development.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)

    if os.path.isfile(weights_path):
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    else:
        warnings.warn(
            f"Weights file '{weights_path}' not found — using randomly initialized "
            "weights. Predictions will not be meaningful until a trained checkpoint "
            "is provided (see deepfake_model.py / DEEPGUARD_WEIGHTS env var).",
            stacklevel=2,
        )

    return model.eval().to(device)


def predict(model: torch.nn.Module, transform: transforms.Compose, image, device: torch.device) -> dict:
    """Run inference on a single PIL image and return class -> probability."""
    img = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img)
        probs = torch.softmax(logits, dim=1)[0]
    return {name: round(probs[i].item(), 3) for i, name in enumerate(CLASS_NAMES)}
