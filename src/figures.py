#!/usr/bin/env python3
"""Build every figure from the saved results of both experiments."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import auroc, load_config

BLUE = "#2c7fb8"
RED = "#d7191c"
GREY = "#9aa0a6"
GREEN = "#4daf4a"


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def style():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
        }
    )


def roc_curve(y_true, y_score):
    order = np.argsort(-y_score)
    y = np.asarray(y_true)[order]
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    return np.concatenate([[0], fpr]), np.concatenate([[0], tpr])


# ---------------------------------------------------------------------------
def fig_pcam_optimism(results_dir, figdir):
    path = results_dir / "pcam" / "results.tsv"
    if not path.exists():
        return
    rows = read_tsv(path)
    labels = ["Random patch split", "Slide held out"]
    order = ["random", "slide"]
    by_split = {r["split"]: r for r in rows}

    internal = [float(by_split[s]["internal_auroc"]) for s in order if s in by_split]
    external = [float(by_split[s]["external_auroc"]) for s in order if s in by_split]
    labels = [labels[i] for i, s in enumerate(order) if s in by_split]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    b1 = ax.bar(x - width / 2, internal, width, label="Own held-out set",
                color=BLUE)
    b2 = ax.bar(x + width / 2, external, width, label="Unseen slides (test set)",
                color=GREY)
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
    ax.axhline(0.5, color=RED, linestyle="--", linewidth=1, label="Chance")
    ax.set_xticks(x, labels)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0, 1.08)
    ax.set_title("What each split claims, and what it delivers")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(figdir / "fig1_pcam_optimism.png")
    plt.close(fig)


def fig_pcam_roc(results_dir, figdir):
    pcam = results_dir / "pcam"
    labels_path = pcam / "test_labels.npy"
    if not labels_path.exists():
        return
    y_true = np.load(labels_path)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for split, colour in (("random", BLUE), ("slide", GREEN)):
        probs_path = pcam / f"test_probs_{split}.npy"
        if not probs_path.exists():
            continue
        y_score = np.load(probs_path)
        fpr, tpr = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, color=colour, linewidth=1.6,
                label=f"{split} split (AUROC {auroc(y_true, y_score):.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Metastasis detection on unseen slides")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(figdir / "fig2_pcam_roc.png")
    plt.close(fig)


def fig_plant_background(results_dir, figdir):
    path = results_dir / "plant" / "results.tsv"
    if not path.exists():
        return
    rows = {r["model"]: r for r in read_tsv(path)}
    chance = float(next(iter(rows.values()))["chance_accuracy"])
    wanted = [
        ("full", "Whole leaf image", BLUE),
        ("background", "Background corners\n(8.8% leaf pixels)", RED),
        ("background_masked", "Background corners,\nevery leaf pixel removed", RED),
    ]
    names, values, colours = [], [], []
    for key, label, colour in wanted:
        if key in rows:
            names.append(label)
            values.append(float(rows[key]["test_accuracy"]))
            colours.append(colour)
    names.append("Chance")
    values.append(chance)
    colours.append(GREY)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bars = ax.bar(names, values, color=colours, width=0.62)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.08)
    n_classes = rows.get("full", rows.get("background"))["classes"]
    ax.set_title(f"Plant disease classification, {n_classes} classes")
    fig.tight_layout()
    fig.savefig(figdir / "fig3_plant_background.png")
    plt.close(fig)


def fig_plant_cam(results_dir, figdir):
    plant = results_dir / "plant"
    img_path = plant / "cam_examples.npy"
    cam_path = plant / "cam_maps.npy"
    if not (img_path.exists() and cam_path.exists()):
        return
    images = np.load(img_path)
    cams = np.load(cam_path)
    names = []
    label_file = plant / "cam_labels.txt"
    if label_file.exists():
        names = label_file.read_text().strip().split("\n")

    n = min(len(images), 8)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.4))
    if n == 1:
        axes = axes.reshape(2, 1)
    for i in range(n):
        axes[0, i].imshow(images[i])
        axes[0, i].set_axis_off()
        if i < len(names):
            short = names[i].replace("___", " ").replace("_", " ")
            axes[0, i].set_title(short[:22], fontsize=6)
        axes[1, i].imshow(images[i])
        axes[1, i].imshow(cams[i], cmap="jet", alpha=0.45)
        axes[1, i].set_axis_off()
    axes[0, 0].set_ylabel("image")
    axes[1, 0].set_ylabel("attention")
    fig.suptitle("Where the whole-image model looks (Grad-CAM)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figdir / "fig4_plant_gradcam.png")
    plt.close(fig)


def fig_plant_attention(results_dir, figdir):
    path = results_dir / "plant" / "attention.tsv"
    if not path.exists():
        return
    rows = read_tsv(path)
    off = np.array([float(r["attention_off_leaf"]) for r in rows])
    leaf = np.array([float(r["leaf_pixel_fraction"]) for r in rows])
    uniform = float(1 - leaf.mean())

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.hist(off, bins=30, color=BLUE, edgecolor="white")
    ax.axvline(uniform, color=RED, linestyle="--", linewidth=1.4,
               label=f"If attention were uniform ({uniform:.2f})")
    ax.axvline(float(off.mean()), color="black", linewidth=1.4,
               label=f"Observed mean ({off.mean():.2f})")
    ax.set_xlabel("Share of model attention falling off the leaf")
    ax.set_ylabel("Test images")
    ax.set_title("How much attention lands on background")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "fig5_plant_attention.png")
    plt.close(fig)


def fig_training_curves(results_dir, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    drawn = False
    for ax, (name, key, metric) in zip(
        axes,
        [("pcam", "val_auroc", "validation AUROC"),
         ("plant", "val_accuracy", "validation accuracy")],
    ):
        run_path = results_dir / name / "run.json"
        if not run_path.exists():
            ax.set_axis_off()
            continue
        with open(run_path) as fh:
            run = json.load(fh)
        for label, history in run.get("history", {}).items():
            epochs = [h["epoch"] for h in history]
            values = [h.get(key, h.get("val_accuracy")) for h in history]
            if any(v is None for v in values):
                continue
            ax.plot(epochs, values, marker="o", markersize=3, label=label)
            drawn = True
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"{name}: training progress")
        ax.legend(frameon=False, fontsize=8)
    if drawn:
        fig.tight_layout()
        fig.savefig(figdir / "fig6_training_curves.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results"])
    figdir = results_dir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    style()

    fig_pcam_optimism(results_dir, figdir)
    fig_pcam_roc(results_dir, figdir)
    fig_plant_background(results_dir, figdir)
    fig_plant_cam(results_dir, figdir)
    fig_plant_attention(results_dir, figdir)
    fig_training_curves(results_dir, figdir)

    made = sorted(p.name for p in figdir.glob("*.png"))
    print(f"wrote {len(made)} figures to {figdir}")
    for name in made:
        print(f"  {name}")


if __name__ == "__main__":
    main()
