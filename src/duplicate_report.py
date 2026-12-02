#!/usr/bin/env python3
"""Near-duplicate leakage in PlantVillage, measured at several thresholds.

A single Hamming threshold is not enough to report honestly. Average hashing
is coarse, and grouping by union-find lets long chains of merely similar images
collapse into one enormous group, which would inflate any leakage figure. So
this reports the whole picture:

  * leakage at thresholds from 0 (byte-identical hash) upward
  * the size of the largest group at each threshold
  * how many classes the largest group spans, which is the direct test for
    chaining: genuine duplicates of one photograph are all the same class, so
    a group spanning many classes is an artefact of the threshold, not a
    finding

Run after train_plant.py, which saves the split this reuses.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_plant as dpl
import duplicates as dup
from common import load_config, save_table, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--thresholds", type=int, nargs="*", default=[0, 1, 2, 4, 6])
    args = ap.parse_args()

    cfg = load_config(args.config)
    pl = cfg["plant"]
    set_seed(cfg["seed"])
    outdir = Path(cfg["paths"]["results"]) / "plant"

    root = dpl.find_dataset_root(cfg["paths"]["plant"])
    frame = dpl.index_images(root)
    labels = frame["label"].to_numpy()

    # Reuse the exact split the models were trained on.
    index_path = outdir / "test_index.npy"
    if index_path.exists():
        test_idx = np.load(index_path)
        train_idx = np.setdiff1d(np.arange(len(frame)), test_idx)
        print(f"  reusing saved split: {len(test_idx):,} test images")
    else:
        train_idx, _, test_idx = dpl.split_stratified(
            frame, pl["val_fraction"], pl["test_fraction"], cfg["seed"]
        )
        print("  saved split not found, recomputing")

    print(f"hashing {len(frame):,} images")
    hashed = dup.hash_frame(frame, pl["ahash_size"])
    hashes = hashed["ahash"].to_list()

    rows = []
    for threshold in args.thresholds:
        groups = dup.group_near_duplicates(hashes, max_distance=threshold)
        report = dup.leakage_report(frame, train_idx, test_idx, groups)

        multi = [g for g in groups if len(g) > 1]
        largest = max(groups, key=len) if groups else []
        classes_in_largest = len(set(labels[largest])) if len(largest) > 1 else 0
        # Averaged over real duplicate groups, how class-pure are they?
        purity = (
            float(np.mean([len(set(labels[g])) for g in multi])) if multi else 0.0
        )

        rows.append(
            {
                "hamming_threshold": threshold,
                "duplicate_groups": report["duplicate_groups"],
                "images_in_a_group": report["images_in_a_duplicate_group"],
                "largest_group": report["largest_group"],
                "classes_in_largest_group": classes_in_largest,
                "mean_classes_per_group": round(purity, 2),
                "test_images": report["test_images"],
                "test_with_training_duplicate": report["test_images_with_a_training_near_duplicate"],
                "test_leakage_pct": report["test_leakage_pct"],
            }
        )
        print(f"  distance {threshold}: {report['test_leakage_pct']:.1f}% leakage, "
              f"largest group {report['largest_group']} images spanning "
              f"{classes_in_largest} classes")

    save_table(rows, outdir / "duplicate_thresholds.tsv")

    print("\nHow to read this")
    print("  A group spanning many classes is chaining, not duplication: coarse")
    print("  hashes of different leaves on the same backdrop link together. The")
    print("  trustworthy figure is the strictest threshold whose largest group")
    print("  stays inside one class.")


if __name__ == "__main__":
    main()
