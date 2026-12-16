import gradio as gr
import pytest
from PIL import Image

from app import classify_batch


def test_classify_batch_rejects_empty_list():
    with pytest.raises(gr.Error, match="No images provided"):
        classify_batch([])


def test_classify_batch_rejects_unreadable_file(tmp_path):
    """A file that isn't a decodable image must surface as a clean gr.Error.

    Image.open() raises OSError (UnidentifiedImageError is a subclass) for
    this, not ValueError/TypeError, so this previously escaped as an
    unhandled stack trace instead of a Gradio error toast.
    """
    bogus = tmp_path / "not-an-image.jpg"
    bogus.write_bytes(b"this is not image data")

    with pytest.raises(gr.Error, match="Could not read"):
        classify_batch([str(bogus)])


def test_classify_batch_rejects_truncated_file(tmp_path):
    """A truncated-but-otherwise-valid image also raises OSError from PIL."""
    path = tmp_path / "truncated.jpg"
    image = Image.new("RGB", (50, 50), color=(1, 2, 3))
    image.save(path, format="JPEG")
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 200])

    with pytest.raises(gr.Error, match="Could not read"):
        classify_batch([str(path)])


def test_classify_batch_returns_per_file_results(tmp_path):
    paths = []
    for i, color in enumerate([(10, 20, 30), (200, 150, 100)]):
        path = tmp_path / f"image-{i}.png"
        Image.new("RGB", (40, 40), color=color).save(path, format="PNG")
        paths.append(str(path))

    results = classify_batch(paths)

    assert [r["file"] for r in results] == [f"image-{i}.png" for i in range(len(paths))]
    for result in results:
        assert {"FAKE", "REAL"} <= set(result.keys())
