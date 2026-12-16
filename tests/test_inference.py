import warnings

import pytest
import torch
from PIL import Image

from inference import CLASS_NAMES, MAX_BATCH_SIZE, build_transform, load_model, predict, predict_batch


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


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "CMYK"])
def test_predict_converts_non_rgb_images(mode):
    """Grayscale/RGBA/palette/CMYK uploads must not crash the 3-channel model."""
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()
    image = Image.new(mode, (100, 100))

    result = predict(model, transform, image, device)

    assert set(result.keys()) == set(CLASS_NAMES)
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-2)


def test_predict_rejects_none_image():
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()

    with pytest.raises(ValueError, match="No image provided"):
        predict(model, transform, None, device)


def test_predict_rejects_non_image_input():
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()

    with pytest.raises(TypeError, match="Expected a PIL.Image"):
        predict(model, transform, "not-an-image", device)


def test_predict_batch_returns_one_result_per_image(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()
    images = [dummy_image, Image.new("L", (100, 100)), Image.new("RGBA", (50, 80))]

    results = predict_batch(model, transform, images, device)

    assert len(results) == len(images)
    for result in results:
        assert set(result.keys()) == set(CLASS_NAMES)
        assert sum(result.values()) == pytest.approx(1.0, abs=1e-2)


def test_predict_batch_matches_single_predict(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()
    other_image = Image.new("RGB", (64, 64), color=(10, 200, 30))

    batch_results = predict_batch(model, transform, [dummy_image, other_image], device)
    single_results = [
        predict(model, transform, dummy_image, device),
        predict(model, transform, other_image, device),
    ]

    assert batch_results == single_results


def test_predict_batch_rejects_empty_list():
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()

    with pytest.raises(ValueError, match="No images provided"):
        predict_batch(model, transform, [], device)


def test_predict_batch_rejects_none_in_list(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()

    with pytest.raises(ValueError, match="No image provided"):
        predict_batch(model, transform, [dummy_image, None], device)


def test_predict_batch_rejects_non_image_in_list(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()

    with pytest.raises(TypeError, match="Expected a PIL.Image"):
        predict_batch(model, transform, [dummy_image, 42], device)


def test_predict_batch_rejects_batch_over_default_limit(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()
    images = [dummy_image] * (MAX_BATCH_SIZE + 1)

    with pytest.raises(ValueError, match="exceeds the maximum"):
        predict_batch(model, transform, images, device)


def test_predict_batch_allows_exactly_the_default_limit(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()
    images = [dummy_image] * MAX_BATCH_SIZE

    results = predict_batch(model, transform, images, device)

    assert len(results) == MAX_BATCH_SIZE


def test_predict_batch_respects_custom_max_batch_size(dummy_image):
    device = torch.device("cpu")
    model = load_model(weights_path="does-not-exist.pth", device=device)
    transform = build_transform()
    images = [dummy_image, dummy_image, dummy_image]

    with pytest.raises(ValueError, match="exceeds the maximum of 2"):
        predict_batch(model, transform, images, device, max_batch_size=2)
