# DeepGuard AI – Deepfake Face Detection

A deepfake detection system built with PyTorch and Vision Transformer (ViT-B/16), trained on the Celeb-DF v2 dataset (CVPR 2020).

## Results

| Epoch | Train Acc | Val Acc | Val Loss |
|-------|-----------|---------|----------|
| 1     | 93.1%     | 96.4%   | 0.0908   |
| 2     | 97.5%     | 98.4%   | 0.0423   |
| 3     | 98.6%     | 99.3%   | 0.0240   |

**Best Validation Accuracy: 99.3%**

## Dataset

[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) — large-scale challenging deepfake dataset presented at CVPR 2020.
- Train: 80,824 images (fake + real)
- Val: 10,104 images

## Model Architecture

- Base: `vit_base_patch16_224` pretrained on ImageNet (via timm)
- Partial freezing: only top 3 transformer blocks (9, 10, 11) + head fine-tuned
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-2)
- Scheduler: CosineAnnealingLR

## Tech Stack

Python, PyTorch, timm, torchvision, Gradio

## Training

pip install torch torchvision timm
python deepfake_model.py

## Inference

pip install gradio
python app.py
