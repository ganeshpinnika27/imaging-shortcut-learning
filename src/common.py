"""Shared helpers: config, seeding, device selection and metrics."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "conf" / "config.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    # Resolve paths relative to the project root so scripts can be run from
    # anywhere.
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = str((ROOT / value).resolve())
    return cfg


def set_seed(seed):
    """Seed every source of randomness we rely on.

    This does not make MPS bitwise deterministic, but it fixes the data order,
    the splits and the weight initialisation, which is what matters for being
    able to repeat a result.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested="mps"):
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def auroc(y_true, y_score):
    """AUROC via the rank identity, which avoids a sklearn import in hot loops."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score), dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Average ranks within ties so tied scores do not bias the estimate.
    _, inverse, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(counts))
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auroc_ci(y_true, y_score, n_boot=2000, seed=0):
    """Percentile bootstrap interval for AUROC."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(auroc(y_true[idx], y_score[idx]))
    if not values:
        return (float("nan"), float("nan"))
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high))


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def top_k_accuracy(y_true, logits, k=5):
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(y_true, top)]))


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    print(f"  wrote {path}")


def save_table(rows, path, columns=None):
    """Write a list of dicts as a TSV."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    columns = columns or list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}")
