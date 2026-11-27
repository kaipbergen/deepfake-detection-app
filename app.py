import gradio as gr
import torch

from inference import build_transform, load_model, predict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(device=device)
transform = build_transform()


def classify(image):
    try:
        return predict(model, transform, image, device)
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc))


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=2),
    title="DeepGuard AI – Deepfake Detection",
    description="Vision Transformer (ViT-B/16) trained on Celeb-DF v2 (CVPR 2020) | Val Accuracy: 99.3%"
)

if __name__ == "__main__":
    demo.launch()
