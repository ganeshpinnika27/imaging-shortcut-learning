#!/usr/bin/env python3
"""Experiment 2: can plant disease be predicted from the backdrop alone?

Three things are measured on PlantVillage:

  1. a normal classifier on whole leaf images, which is the headline number
     everyone reports
  2. the same architecture trained only on crops from the image corners, which
     contain the photographic backdrop and almost no leaf tissue
  3. how many test images have a near-duplicate in the training set, which is
     the other way a random split flatters this dataset

If the background-only model scores far above chance, then the headline
accuracy does not demonstrate that the model recognises disease.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_plant as dpl
import duplicates as dup
from common import (accuracy, get_device, load_config, save_json, save_table,
                    set_seed, top_k_accuracy)
from model import build_model, evaluate, make_loader, train_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--skip-duplicates", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pl = cfg["plant"]
    if args.epochs:
        pl["epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    outdir = Path(cfg["paths"]["results"]) / "plant"
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["paths"]["results"]).parent / "data" / "cache"
    print(f"device: {device}")

    # ---- index -----------------------------------------------------------
    print("\n[1/5] indexing images")
    root = dpl.find_dataset_root(cfg["paths"]["plant"])
    print(f"  using {root}")
    frame = dpl.index_images(root)
    n_classes = int(frame["label"].nunique())
    chance = 1.0 / n_classes
    print(f"  {len(frame):,} images across {n_classes} classes "
          f"(chance accuracy {chance:.3%})")
    counts = frame["class_name"].value_counts()
    print(f"  class sizes: min {counts.min()}, median {int(counts.median())}, "
          f"max {counts.max()}")
    save_table(
        [{"class_name": k, "images": int(v)} for k, v in counts.sort_index().items()],
        outdir / "class_counts.tsv",
    )

    train_idx, val_idx, test_idx = dpl.split_stratified(
        frame, pl["val_fraction"], pl["test_fraction"], cfg["seed"]
    )
    print(f"  split: {len(train_idx):,} train, {len(val_idx):,} val, "
          f"{len(test_idx):,} test")

    # ---- near-duplicate leakage -----------------------------------------
    leak = {}
    if not args.skip_duplicates:
        print("\n[2/5] near-duplicate check")
        hashed = dup.hash_frame(frame, pl["ahash_size"])
        groups = dup.group_near_duplicates(
            hashed["ahash"].to_list(), pl["ahash_max_distance"]
        )
        leak = dup.leakage_report(frame, train_idx, test_idx, groups)
        for key, value in leak.items():
            print(f"  {key}: {value}")
        save_table([leak], outdir / "duplicate_leakage.tsv")
    else:
        print("\n[2/5] near-duplicate check skipped")

    # ---- the two models --------------------------------------------------
    results = []
    histories = {}
    for mode in ("full", "background", "background_masked"):
        print(f"\n[3/5] caching images: {mode}")
        cache = cache_dir / f"plant_{mode}_{pl['image_size']}.npy"
        images = dpl.build_cache(
            frame, pl["image_size"], cache, mode=mode,
            crop=pl["background_crop"], corners=pl["background_corners"],
        )

        print(f"\n[4/5] training: {mode}")
        set_seed(cfg["seed"])  # identical initialisation for both runs
        labels = frame["label"].to_numpy()
        train_loader = make_loader(
            dpl.PlantDataset(images[train_idx], labels[train_idx],
                             augment=True, seed=cfg["seed"]),
            pl["batch_size"], True, cfg["num_workers"],
        )
        val_loader = make_loader(
            dpl.PlantDataset(images[val_idx], labels[val_idx]),
            pl["batch_size"], False, cfg["num_workers"],
        )
        test_loader = make_loader(
            dpl.PlantDataset(images[test_idx], labels[test_idx]),
            pl["batch_size"], False, cfg["num_workers"],
        )

        net = build_model(pl["arch"], num_classes=n_classes,
                          pretrained=pl["pretrained"])
        history = train_model(
            net, train_loader, val_loader, device,
            epochs=pl["epochs"], lr=pl["lr"], weight_decay=pl["weight_decay"],
            label=mode,
        )
        histories[mode] = history

        test_labels, test_preds, test_probs, test_logits = evaluate(
            net, test_loader, device, num_classes=n_classes
        )
        acc = accuracy(test_labels, test_preds)
        row = {
            "model": mode,
            "input": {
                "full": "whole leaf image",
                "background": f"{pl['background_corners']} corner crops of "
                              f"{pl['background_crop']} px",
                "background_masked": f"{pl['background_corners']} corner crops with "
                                     "every leaf pixel painted out",
            }[mode],
            "classes": n_classes,
            "test_n": int(len(test_labels)),
            "test_accuracy": round(acc, 4),
            "test_top5_accuracy": round(top_k_accuracy(test_labels, test_logits, 5), 4),
            "chance_accuracy": round(chance, 4),
            "times_better_than_chance": round(acc / chance, 1),
        }
        results.append(row)
        print(f"  {mode}: test accuracy {acc:.4f} "
              f"({row['times_better_than_chance']}x chance)")

        np.save(outdir / f"test_preds_{mode}.npy", test_preds)
        torch.save(net.state_dict(), outdir / f"model_{mode}.pt")

    np.save(outdir / "test_labels.npy", frame["label"].to_numpy()[test_idx])
    np.save(outdir / "test_index.npy", test_idx)
    save_table(results, outdir / "results.tsv")

    class_names = (
        frame.drop_duplicates("label").sort_values("label")["class_name"].to_list()
    )
    save_json(
        {
            "config": pl,
            "seed": cfg["seed"],
            "device": str(device),
            "dataset_root": str(root),
            "classes": class_names,
            "duplicate_leakage": leak,
            "history": histories,
            "results": results,
        },
        outdir / "run.json",
    )

    print("\n[5/5] summary")
    by_model = {r["model"]: r for r in results}
    print(f"  whole image:          {by_model['full']['test_accuracy']:.1%}")
    print(f"  background corners:   {by_model['background']['test_accuracy']:.1%}")
    print(f"  corners, leaf masked: {by_model['background_masked']['test_accuracy']:.1%}")
    print(f"  chance:               {chance:.1%}")
    print("  A background-only model well above chance means the class is partly")
    print("  identifiable without the leaf, so the headline accuracy overstates")
    print("  what has been learned about disease.")


if __name__ == "__main__":
    main()
