#!/usr/bin/env python3
"""Build tiny synthetic versions of both datasets, with known answers.

The point is not only that the code runs. Both experiments are designed to
detect a specific problem, so the test data has that problem deliberately
planted and the checker asserts it was found:

  PCam-like    patches carry a per-slide colour tint as well as the real
               signal, so a random patch split can learn the tint and score
               higher than a slide-held-out split
  Plant-like   the backdrop colour is correlated with the class, so a model
               shown only the corners must score well above chance

Nothing here is used for any reported result.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

PATCH = 96
PLANT_SIZE = 128


def make_pcam(outdir, n_slides=16, per_slide=140, seed=42):
    """Patches with a weak real signal plus a confounding per-slide tint.

    Two properties make this a genuine test of slide leakage, and both mirror
    real pathology data:

    1. Slides are skewed towards one class, as real slides are: a tumour slide
       is mostly tumour patches and a normal slide has none. Slide identity
       therefore predicts the label.
    2. Each slide has its own colour tint, standing in for its staining batch
       and scanner.

    Together these mean a model can read the tint, infer the slide, and guess
    the label without looking at the tissue. That shortcut works on held-out
    patches from the same slides and fails on new slides, which is exactly the
    effect the experiment is built to measure. The genuine signal is kept weak
    so there is room for the shortcut to show.
    """
    rng = np.random.default_rng(seed)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for split, slides in (("train", range(n_slides)), ("test", range(100, 110))):
        slides = list(slides)
        rows, images, labels = [], [], []
        for position, slide in enumerate(slides):
            tint = rng.integers(-28, 28, size=3)
            # Alternate tumour-rich and tumour-poor slides.
            tumour_rate = 0.85 if position % 2 == 0 else 0.15
            for _ in range(per_slide):
                label = int(rng.random() < tumour_rate)
                img = rng.integers(118, 138, size=(PATCH, PATCH, 3)).astype(np.int16)
                img += tint
                if label:
                    # The genuine signal: a faintly darker nucleus-like centre.
                    # Deliberately near the noise floor, so that a model which
                    # can instead read the slide tint will prefer to.
                    cy, cx = PATCH // 2, PATCH // 2
                    yy, xx = np.ogrid[:PATCH, :PATCH]
                    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= 10 ** 2
                    img[disc] -= 4
                img += rng.integers(-22, 22, size=(PATCH, PATCH, 3))
                images.append(np.clip(img, 0, 255).astype(np.uint8))
                labels.append(label)
                rows.append(
                    {
                        "coord_y": int(rng.integers(0, 100000)),
                        "coord_x": int(rng.integers(0, 100000)),
                        "tumor_patch": bool(label),
                        "center_tumor_patch": bool(label),
                        "wsi": f"synthetic_slide_{slide:03d}",
                    }
                )

        images = np.stack(images)
        labels = np.array(labels, dtype=np.uint8).reshape(-1, 1, 1, 1)
        with h5py.File(outdir / f"{split}_x.h5", "w") as fh:
            fh.create_dataset("x", data=images)
        with h5py.File(outdir / f"{split}_y.h5", "w") as fh:
            fh.create_dataset("y", data=labels)

        import csv

        with open(outdir / f"{split}_meta.csv", "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["", "coord_y", "coord_x", "tumor_patch",
                            "center_tumor_patch", "wsi"],
            )
            writer.writeheader()
            for i, row in enumerate(rows):
                writer.writerow({"": i, **row})
        print(f"  {split}: {len(images)} patches across {len(slides)} slides")


def make_plant(outdir, n_classes=6, per_class=70, seed=42):
    """Leaves on a backdrop whose colour gives the class away."""
    rng = np.random.default_rng(seed)
    outdir = Path(outdir)
    if outdir.exists():
        shutil.rmtree(outdir)
    root = outdir / "synthetic_plant_dataset"

    for class_index in range(n_classes):
        class_dir = root / f"Crop___disease_{class_index:02d}"
        class_dir.mkdir(parents=True, exist_ok=True)
        # The planted shortcut: backdrop brightness encodes the class.
        backdrop = 60 + class_index * 28
        for j in range(per_class):
            img = np.full((PLANT_SIZE, PLANT_SIZE, 3), backdrop, dtype=np.int16)
            img += rng.integers(-6, 6, size=(PLANT_SIZE, PLANT_SIZE, 3))
            # A green blob in the middle standing in for the leaf. Its texture
            # also varies by class, so the full-image model has real signal too.
            cy, cx = PLANT_SIZE // 2, PLANT_SIZE // 2
            yy, xx = np.ogrid[:PLANT_SIZE, :PLANT_SIZE]
            radius = 38 + int(rng.integers(-4, 5))
            leaf = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
            img[leaf] = [40, 120 + class_index * 10, 40]
            spots = rng.random((PLANT_SIZE, PLANT_SIZE)) < (0.002 * (class_index + 1))
            img[leaf & spots] = [90, 70, 30]
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(
                class_dir / f"image_{j:04d}.jpg", quality=92
            )
    print(f"  plant: {n_classes} classes x {per_class} images at {root}")
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="tests/data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.outdir)
    print("building synthetic PCam")
    make_pcam(out / "pcam", seed=args.seed)
    print("building synthetic PlantVillage")
    make_plant(out / "plantvillage", seed=args.seed)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
