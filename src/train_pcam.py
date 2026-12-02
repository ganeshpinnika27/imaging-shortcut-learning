#!/usr/bin/env python3
"""Experiment 1: does a random patch split overstate generalisation?

Two models are trained on the same PatchCamelyon training patches, differing
only in how the held-out portion was chosen:

  random  patches shuffled and cut, so patches from one slide land on both sides
  slide   whole slides held out, so no slide contributes to both sides

Each model is scored on its own held-out portion, and then both are scored on
PCam's official test set, which comes from slides neither model has seen. The
gap between a model's own estimate and its external score is the quantity of
interest: it is how much you would have fooled yourself.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_pcam as dp
from common import (accuracy, auroc, bootstrap_auroc_ci, get_device, load_config,
                    save_json, save_table, set_seed)
from model import build_model, evaluate, make_loader, train_model


def score(labels, probs):
    positive = probs[:, 1]
    low, high = bootstrap_auroc_ci(labels, positive, n_boot=2000, seed=0)
    return {
        "n": int(len(labels)),
        "accuracy": round(accuracy(labels, probs.argmax(axis=1)), 4),
        "auroc": round(auroc(labels, positive), 4),
        "auroc_ci_low": round(low, 4),
        "auroc_ci_high": round(high, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--subsample", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    pc = cfg["pcam"]
    if args.epochs:
        pc["epochs"] = args.epochs
    if args.subsample:
        pc["subsample"] = args.subsample

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    pcam_dir = cfg["paths"]["pcam"]
    outdir = Path(cfg["paths"]["results"]) / "pcam"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")

    # ---- data ------------------------------------------------------------
    print("\n[1/5] reading metadata and labels")
    meta = dp.read_meta(pcam_dir, "train")
    labels_all = dp.read_labels(pcam_dir, "train")
    n_total = len(labels_all)
    print(f"  {n_total:,} training patches from {meta['wsi'].nunique()} slides")

    keep = dp.subsample_indices(n_total, pc["subsample"], cfg["seed"])
    meta_sub = meta.iloc[keep].reset_index(drop=True)
    labels_sub = labels_all[keep]
    print(f"  using {len(keep):,} patches from {meta_sub['wsi'].nunique()} slides "
          f"({labels_sub.mean():.1%} positive)")

    print("\n[2/5] loading patch images into memory")
    images = dp.load_images(pcam_dir, "train", keep)
    print(f"  {images.nbytes / 1e9:.2f} GB in memory")

    print("\n[3/5] building the two splits")
    split_info = []
    rand_train, rand_val = dp.split_random(len(keep), pc["val_fraction"], cfg["seed"])
    split_info.append(dp.describe_split("random", meta_sub, rand_train, rand_val))
    slide_train, slide_val, held_slides = dp.split_by_slide(
        meta_sub, pc["val_fraction"], cfg["seed"]
    )
    split_info.append(dp.describe_split("slide", meta_sub, slide_train, slide_val))
    save_table(split_info, outdir / "splits.tsv")

    # ---- official test set, loaded once and shared -----------------------
    print("\n[4/5] loading the official test set")
    test_n = dp.count_patches(pcam_dir, "test")
    test_labels = dp.read_labels(pcam_dir, "test")
    test_meta = dp.read_meta(pcam_dir, "test")
    test_images = dp.load_images(pcam_dir, "test", np.arange(test_n), verbose=False)
    print(f"  {test_n:,} patches from {test_meta['wsi'].nunique()} slides "
          f"({test_labels.mean():.1%} positive)")
    test_loader = make_loader(
        dp.PCamDataset(test_images, test_labels), pc["batch_size"], False,
        cfg["num_workers"]
    )

    # ---- train one model per split ---------------------------------------
    print("\n[5/5] training")
    results, histories = [], {}
    for name, train_idx, val_idx in (
        ("random", rand_train, rand_val),
        ("slide", slide_train, slide_val),
    ):
        print(f"\n--- split: {name} ---")
        set_seed(cfg["seed"])  # identical initialisation for both runs
        train_loader = make_loader(
            dp.PCamDataset(images[train_idx], labels_sub[train_idx],
                           augment=True, seed=cfg["seed"]),
            pc["batch_size"], True, cfg["num_workers"],
        )
        val_loader = make_loader(
            dp.PCamDataset(images[val_idx], labels_sub[val_idx]),
            pc["batch_size"], False, cfg["num_workers"],
        )

        net = build_model(pc["arch"], num_classes=2, pretrained=pc["pretrained"])
        history = train_model(
            net, train_loader, val_loader, device,
            epochs=pc["epochs"], lr=pc["lr"], weight_decay=pc["weight_decay"],
            label=name,
            eval_fn=lambda y, p, pr: {"val_auroc": round(auroc(y, pr[:, 1]), 4)},
        )
        histories[name] = history

        val_labels, _, val_probs, _ = evaluate(net, val_loader, device)
        internal = score(val_labels, val_probs)
        ext_labels, _, ext_probs, _ = evaluate(net, test_loader, device)
        external = score(ext_labels, ext_probs)

        row = {
            "split": name,
            "train_patches": len(train_idx),
            "internal_n": internal["n"],
            "internal_accuracy": internal["accuracy"],
            "internal_auroc": internal["auroc"],
            "internal_auroc_ci": f"{internal['auroc_ci_low']} to {internal['auroc_ci_high']}",
            "external_n": external["n"],
            "external_accuracy": external["accuracy"],
            "external_auroc": external["auroc"],
            "external_auroc_ci": f"{external['auroc_ci_low']} to {external['auroc_ci_high']}",
            "auroc_optimism": round(internal["auroc"] - external["auroc"], 4),
            "accuracy_optimism": round(internal["accuracy"] - external["accuracy"], 4),
        }
        results.append(row)
        print(f"  {name}: internal AUROC {internal['auroc']:.4f}, "
              f"external AUROC {external['auroc']:.4f}, "
              f"optimism {row['auroc_optimism']:+.4f}")

        np.save(outdir / f"test_probs_{name}.npy", ext_probs[:, 1])
        torch.save(net.state_dict(), outdir / f"model_{name}.pt")

    np.save(outdir / "test_labels.npy", test_labels)
    save_table(results, outdir / "results.tsv")
    save_json(
        {
            "config": pc,
            "seed": cfg["seed"],
            "device": str(device),
            "train_slides_total": int(meta_sub["wsi"].nunique()),
            "held_out_slides": held_slides,
            "history": histories,
            "results": results,
        },
        outdir / "run.json",
    )

    print("\nSummary")
    print("  A random patch split reports a higher score than it can deliver on new")
    print("  slides. The slide-held-out split is the honest estimate, and the gap")
    print("  between the two is the optimism a random split introduces.")


if __name__ == "__main__":
    main()
