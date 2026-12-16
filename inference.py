"""Model loading and inference helpers for DeepGuard AI.

Kept separate from app.py so the preprocessing/inference logic can be
unit tested without needing gradio installed.
"""
import os
import warnings

import timm
import torch
from PIL import Image
from torchvision import transforms

# Matches torchvision.datasets.ImageFolder's alphabetical class ordering
# ("fake" < "real") used when the model was trained in deepfake_model.py.
CLASS_NAMES = ["FAKE", "REAL"]

DEFAULT_WEIGHTS_PATH = os.environ.get("DEEPGUARD_WEIGHTS", "best_deepguard_vit.pth")

# predict_batch() stacks every image into one tensor before the forward pass,
# so an unbounded list (e.g. a script hammering app.py's Batch tab with
# hundreds of large images in one request) would build one huge tensor in
# memory. Override with the DEEPGUARD_MAX_BATCH_SIZE env var if needed.
MAX_BATCH_SIZE = int(os.environ.get("DEEPGUARD_MAX_BATCH_SIZE", "32"))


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
    """Run inference on a single PIL image and return class -> probability.

    Raises ValueError for missing images and TypeError for non-image input,
    so callers (e.g. app.py) can show a clear message instead of the model
    crashing on an unexpected tensor shape. Images in modes other than RGB
    (grayscale, RGBA, palette, ...) are converted to RGB, since the model
    and Normalize([0.5]*3, [0.5]*3) both require exactly 3 channels.
    """
    return predict_batch(model, transform, [image], device)[0]


def predict_batch(
    model: torch.nn.Module,
    transform: transforms.Compose,
    images: list,
    device: torch.device,
    max_batch_size: int = MAX_BATCH_SIZE,
) -> list:
    """Run inference on a list of PIL images in a single forward pass.

    Stacking the images into one batch avoids reloading/re-running the
    model once per image, which matters for anyone scripting against this
    module with more than a handful of images. Validation and RGB
    conversion are the same as predict() applies to a single image; any
    invalid entry raises before the (possibly expensive) forward pass
    runs, with the same ValueError/TypeError types predict() raises.

    Rejects more than max_batch_size images with a ValueError rather than
    silently building one oversized tensor in memory; callers that need to
    process more should chunk the list themselves.
    """
    if not images:
        raise ValueError("No images provided")
    if len(images) > max_batch_size:
        raise ValueError(
            f"Batch of {len(images)} images exceeds the maximum of {max_batch_size}; "
            "split the request into smaller batches."
        )

    tensors = []
    for image in images:
        if image is None:
            raise ValueError("No image provided")
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected a PIL.Image, got {type(image).__name__}")

        if image.mode != "RGB":
            image = image.convert("RGB")

        tensors.append(transform(image))

    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)

    return [
        {name: round(probs[i][j].item(), 3) for j, name in enumerate(CLASS_NAMES)}
        for i in range(len(images))
    ]
