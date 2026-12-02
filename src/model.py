"""Model construction, training loop and evaluation.

Deliberately small and explicit. A ResNet18 is enough for both experiments:
the point is to measure what a competent standard model learns, not to chase
the best possible accuracy.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models


def build_model(arch="resnet18", num_classes=2, pretrained=True):
    """ImageNet-pretrained backbone with a fresh classification head."""
    if arch != "resnet18":
        raise ValueError(f"unsupported arch: {arch}")
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def make_loader(dataset, batch_size, shuffle, num_workers=4):
    # persistent_workers avoids re-spawning workers every epoch, which is a
    # noticeable cost on macOS where processes are spawned rather than forked.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def evaluate(net, loader, device, num_classes=2):
    """Return labels, predicted classes and probabilities for a whole loader."""
    net.eval()
    all_labels, all_logits = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = net(images)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    # Softmax in numpy, shifted for numerical stability.
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    preds = logits.argmax(axis=1)
    return labels, preds, probs, logits


def train_model(net, train_loader, val_loader, device, epochs, lr,
                weight_decay=1e-4, label="model", eval_fn=None):
    """Train, reporting progress each epoch. Returns a per-epoch history.

    No early stopping and no hyperparameter search: both experiments compare
    two training runs with identical settings, so anything tuned per run would
    confound the comparison being made.
    """
    net = net.to(device)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        started = time.time()
        running_loss, seen, correct = 0.0, 0, 0
        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            logits = net(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimiser.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            if step % 100 == 0:
                print(f"    [{label}] epoch {epoch} step {step}: "
                      f"loss {running_loss / seen:.4f} acc {correct / seen:.4f}",
                      flush=True)
        scheduler.step()

        train_loss = running_loss / max(seen, 1)
        train_acc = correct / max(seen, 1)
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_acc, 5),
            "seconds": round(time.time() - started, 1),
        }
        if val_loader is not None:
            labels, preds, probs, _ = evaluate(net, val_loader, device)
            entry["val_accuracy"] = round(float((labels == preds).mean()), 5)
            if eval_fn is not None:
                entry.update(eval_fn(labels, preds, probs))
        history.append(entry)
        print(f"  [{label}] epoch {epoch}/{epochs}: " +
              " ".join(f"{k}={v}" for k, v in entry.items() if k != "epoch"),
              flush=True)
    return history
