# 🛡️ DeepGuard AI – Deepfake Face Detection

A deepfake detection system built with PyTorch and Vision Transformer (ViT-B/16), trained on the Celeb-DF v2 dataset (CVPR 2020), achieving **99.3% validation accuracy**.

## 🎯 Project Highlights

- **Vision Transformer (ViT-B/16)** — state-of-the-art architecture for image classification
- **Celeb-DF v2** — large-scale academic deepfake dataset from CVPR 2020 (80k+ images)
- **Partial layer freezing** — fine-tuned only top 3 transformer blocks to prevent overfitting
- **Gradio web interface** — real-time inference with confidence scores

## 📊 Training Results

| Epoch | Train Acc | Val Acc | Val Loss |
|-------|-----------|---------|----------|
| 1 | 93.1% | 96.4% | 0.0908 |
| 2 | 97.5% | 98.4% | 0.0423 |
| 3 | 98.6% | **99.3%** | 0.0240 |

**Best Validation Accuracy: 99.3%**

## 🏗️ Model Architecture

```
Input Image (224×224)
       ↓
ViT-B/16 (pretrained on ImageNet via timm)
  • Patch size: 16×16
  • Frozen: blocks 0-8
  • Fine-tuned: blocks 9, 10, 11 + head
       ↓
AdamW optimizer (lr=1e-4, weight_decay=1e-2)
CosineAnnealingLR scheduler
       ↓
Binary classification: REAL / FAKE
```

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | PyTorch |
| Model | ViT-B/16 via timm |
| Dataset | Celeb-DF v2 (CVPR 2020) |
| Training | Google Colab (T4 GPU) |
| Interface | Gradio |

## 🎓 Key Implementation Details

### 1️⃣ Partial Layer Freezing
```python
# Freeze all layers first
for name, param in model.named_parameters():
    param.requires_grad = False

# Unfreeze only top 3 transformer blocks + final norm + head
for name, param in model.named_parameters():
    if any(f"blocks.{i}" in name for i in [9, 10, 11]) or "head" in name or "norm" in name:
        param.requires_grad = True
```

### 2️⃣ Why Celeb-DF v2?
Unlike simple GAN-generated datasets, Celeb-DF v2 contains high-quality deepfakes of real celebrities — making detection significantly harder and more realistic.

### 3️⃣ Training Pipeline
```python
# Two-stage training
Stage 1: Train top layers only (frozen base) — 1 epoch
Stage 2: Fine-tune top 3 blocks with low LR — 2 epochs
Optimizer: AdamW with weight decay for regularization
Scheduler: CosineAnnealingLR for smooth convergence
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Train model (expects data/Train and data/Val, see Dataset section below)
python deepfake_model.py --data-dir data --output best_deepguard_vit.pth

# Run inference app
python app.py
```

`app.py` loads weights from `best_deepguard_vit.pth` by default (override with the
`DEEPGUARD_WEIGHTS` environment variable). If the file isn't present it falls back to a
randomly-initialized model and prints a warning, so the UI still runs for local development,
but predictions are meaningless until you train or download real weights.

The UI has two tabs: **Single image** for one-off classification, and **Batch** to upload
several images at once and classify them all in a single forward pass (see
`inference.predict_batch`), returning a per-file breakdown. Batches are capped at 32 images
(override with the `DEEPGUARD_MAX_BATCH_SIZE` environment variable) so a single request can't
build an unbounded tensor in memory; larger jobs should be split into multiple batches.

### Scripting against the model directly

`app.py` only exposes single-image inference through the Gradio UI, but `inference.py` can be
imported directly, including `predict_batch()` for classifying many images in one forward pass
instead of reloading/re-running the model per image:

```python
import torch
from inference import build_transform, load_model, predict_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(device=device)
transform = build_transform()
results = predict_batch(model, transform, [image1, image2, image3], device)
# -> [{"FAKE": 0.02, "REAL": 0.98}, {"FAKE": 0.91, "REAL": 0.09}, ...]
```

`predict_batch()` raises `ValueError` for batches larger than `inference.MAX_BATCH_SIZE`
(32 by default, or the `max_batch_size` argument) — split larger jobs into multiple calls.

### Getting weights without training

This repo doesn't publish a pretrained checkpoint yet (no GitHub Release exists). Once one
does, `scripts/download_weights.py` can fetch it instead of running training yourself:

```bash
python scripts/download_weights.py \
    --url https://github.com/<owner>/<repo>/releases/download/<tag>/best_deepguard_vit.pth \
    --sha256 <expected checksum>
```

The URL can also be set via the `DEEPGUARD_WEIGHTS_URL` environment variable instead of
`--url`. The download goes to a temp file first and is only moved into place once any
`--sha256` check passes, so a failed download never leaves a corrupt `.pth` behind. Pass
`--force` to overwrite an existing file at the destination.

## 📋 Dataset

[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) — presented at CVPR 2020

- **Train:** 80,824 images (fake + real)
- **Val:** 10,104 images
- **Source:** High-quality deepfakes of celebrities

`deepfake_model.py` expects an `ImageFolder`-compatible layout:

```
data/
  Train/
    real/*.jpg
    fake/*.jpg
  Val/
    real/*.jpg
    fake/*.jpg
```

## ✅ Testing

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

Tests cover the preprocessing pipeline, inference output shape/format, the layer-freezing
logic used during training, and `scripts/download_weights.py` — they don't require a trained
checkpoint or GPU. `ruff` (configured in `pyproject.toml`) lints for real errors (undefined
names, unused imports, etc.) without enforcing line-length or stylistic reformatting of the
existing code.

CI (`.github/workflows/`) runs the test suite and lint on every push/PR, and separately scans
new commits for secrets with [gitleaks](https://github.com/gitleaks/gitleaks) (`.gitleaks.toml`
adds a rule for Kaggle API credentials specifically, after one leaked in this repo's early
history — see `DEVLOG.md`).
