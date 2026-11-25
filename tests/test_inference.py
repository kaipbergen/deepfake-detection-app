import warnings

import pytest
import torch
from PIL import Image

from inference import CLASS_NAMES, build_transform, load_model, predict


@pytest.fixture
def dummy_image():
    return Image.new("RGB", (300, 200), color=(128, 64, 200))


def test_transform_output_shape_and_range(dummy_image):
    transform = build_transform()
    tensor = transform(dummy_image)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    # Normalize([0.5]*3, [0.5]*3) maps [0, 1] pixel values to [-1, 1]
    assert tensor.min() >= -1.0 - 1e-5
    assert tensor.max() <= 1.0 + 1e-5


def test_load_model_without_weights_warns_and_returns_eval_model(tmp_path):
    missing_path = tmp_path / "does-not-exist.pth"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = load_model(weights_path=str(missing_path), device=torch.device("cpu"))

    assert any("not found" in str(w.message) for w in caught)
    assert model.training is False


def test_predict_returns_normalized_probabilities(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()

    result = predict(model, transform, dummy_image, device)

    assert set(result.keys()) == set(CLASS_NAMES)
    assert all(0.0 <= p <= 1.0 for p in result.values())
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-2)
