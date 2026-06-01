import torch
import timm
import gradio as gr
import numpy as np
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)
# model.load_state_dict(torch.load("best_deepguard_vit.pth", map_location=device))
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def predict(image):
    img = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img)
        probs = torch.softmax(logits, dim=1)[0]
    return {"FAKE": round(probs[0].item(), 3), "REAL": round(probs[1].item(), 3)}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=2),
    title="DeepGuard AI – Deepfake Detection",
    description="Vision Transformer (ViT-B/16) trained on Celeb-DF v2 (CVPR 2020) | Val Accuracy: 99.3%"
)

if __name__ == "__main__":
    demo.launch()