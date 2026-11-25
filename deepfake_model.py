"""Training script for the DeepGuard AI ViT-B/16 deepfake classifier.

Matches the architecture documented in README.md and loaded by app.py:
a timm ViT-B/16 backbone with only the top 3 transformer blocks, the
final norm layer, and the classification head fine-tuned. Expects a
Celeb-DF v2-style directory layout:

    data/
      Train/
        real/*.jpg
        fake/*.jpg
      Val/
        real/*.jpg
        fake/*.jpg

(this is the structure produced by torchvision.datasets.ImageFolder,
and matches the "fake"/"real" alphabetical class order that app.py
assumes when mapping model outputs to labels.)
"""
import argparse
import os

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

UNFROZEN_BLOCKS = (9, 10, 11)


def build_model(pretrained: bool = True) -> nn.Module:
    """Create a ViT-B/16 with only the top transformer blocks + head trainable."""
    model = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=2)

    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if any(f"blocks.{i}" in name for i in UNFROZEN_BLOCKS) or "head" in name or "norm" in name:
            param.requires_grad = True

    return model


def build_dataloaders(data_dir: str, batch_size: int, num_workers: int):
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "Train"), transform=train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, "Val"), transform=val_transforms)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    print(f"Classes: {train_dataset.classes}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader


def run_epoch(model, loader, device, criterion, optimizer=None):
    """Run one training (optimizer given) or evaluation (optimizer=None) epoch."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(pretrained=True).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    train_loader, val_loader = build_dataloaders(args.data_dir, args.batch_size, args.num_workers)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    for epoch in range(args.epochs):
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
        scheduler.step()

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} - "
            f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.output)
            print(f"Saved new best model to {args.output} (val_acc={val_acc:.4f})")

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Directory containing Train/ and Val/ subfolders")
    parser.add_argument("--output", default="best_deepguard_vit.pth", help="Path to save the best model weights")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
