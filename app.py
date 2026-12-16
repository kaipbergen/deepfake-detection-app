import os

import gradio as gr
import torch
from PIL import Image

from inference import build_transform, load_model, predict, predict_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(device=device)
transform = build_transform()

TITLE = "DeepGuard AI – Deepfake Detection"
DESCRIPTION = "Vision Transformer (ViT-B/16) trained on Celeb-DF v2 (CVPR 2020) | Val Accuracy: 99.3%"


def classify(image):
    try:
        return predict(model, transform, image, device)
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc))


def classify_batch(file_paths):
    if not file_paths:
        raise gr.Error("No images provided")
    try:
        images = [Image.open(path) for path in file_paths]
        results = predict_batch(model, transform, images, device)
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc))
    except OSError as exc:
        # Image.open() raises OSError (including the UnidentifiedImageError
        # subclass) for unreadable/corrupt/truncated files, which gr.Files'
        # file_types=["image"] filter only discourages client-side, not
        # prevents — surface it as a clean error instead of a stack trace.
        raise gr.Error(f"Could not read one of the uploaded files: {exc}")
    return [
        {"file": os.path.basename(path), **result}
        for path, result in zip(file_paths, results)
    ]


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")

    with gr.Tab("Single image"):
        single_input = gr.Image(type="pil")
        single_output = gr.Label(num_top_classes=2)
        single_input.change(classify, inputs=single_input, outputs=single_output)

    with gr.Tab("Batch"):
        batch_input = gr.Files(file_types=["image"], label="Images")
        batch_button = gr.Button("Classify batch")
        batch_output = gr.JSON(label="Results")
        batch_button.click(classify_batch, inputs=batch_input, outputs=batch_output)

if __name__ == "__main__":
    demo.launch()
