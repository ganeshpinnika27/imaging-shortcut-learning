"""PlantVillage loading, plus the background-only probe.

PlantVillage leaves were photographed against a plain backdrop, one session per
collection. If the backdrop differs systematically between classes, a model can
identify the disease without ever looking at the leaf. This module builds both
the normal dataset and a background-only version so that can be measured
rather than assumed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def find_dataset_root(extracted_dir):
    """Locate the directory whose subdirectories are the class folders.

    The distribution ships more than one copy, including a pre-augmented one.
    The augmented copy is avoided on purpose: it contains rotated and flipped
    duplicates of the same photograph, so any random split would put copies of
    one leaf on both sides and the accuracy would be meaningless.
    """
    extracted = Path(extracted_dir)
    candidates = []
    for directory in sorted(p for p in extracted.rglob("*") if p.is_dir()):
        subdirs = [d for d in directory.iterdir() if d.is_dir()]
        if len(subdirs) < 5:
            continue
        n_images = sum(
            1
            for d in subdirs[:3]
            for f in list(d.iterdir())[:50]
            if f.suffix in IMAGE_SUFFIXES
        )
        if n_images > 0:
            candidates.append((directory, len(subdirs)))

    if not candidates:
        raise SystemExit(f"no class directories found under {extracted}")

    # Prefer a copy that is not the augmented one; otherwise take the richest.
    plain = [c for c in candidates if "augment" not in c[0].name.lower()
             or "without" in c[0].name.lower()]
    pool = plain or candidates
    root = max(pool, key=lambda c: c[1])[0]
    return root


def index_images(root, exclude=("Background_without_leaves",)):
    """One row per image: path, class name and integer label.

    This distribution ships an extra `Background_without_leaves` folder of
    backdrop photographs with no plant in them. It is not a crop or a disease,
    and including it would distort both experiments: the whole-image model gets
    a free class, and the background probe gets one it can solve by definition.
    Dropping it leaves 54,305 images across 38 classes, which is the canonical
    PlantVillage benchmark that published accuracies refer to.
    """
    root = Path(root)
    excluded = set(exclude or ())
    class_dirs = sorted(
        d for d in root.iterdir() if d.is_dir() and d.name not in excluded
    )
    skipped = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name in excluded)
    if skipped:
        print(f"  excluding non-plant classes: {', '.join(skipped)}")
    rows = []
    for class_index, directory in enumerate(class_dirs):
        for path in sorted(directory.iterdir()):
            if path.suffix in IMAGE_SUFFIXES:
                rows.append(
                    {
                        "path": str(path),
                        "class_name": directory.name,
                        "label": class_index,
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit(f"no images found under {root}")
    return frame


def split_stratified(frame, val_fraction, test_fraction, seed):
    """Stratified random split, keeping class proportions in each part."""
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    for _, group in frame.groupby("label"):
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test_fraction))
        n_val = int(round(n * val_fraction))
        test_parts.append(idx[:n_test])
        val_parts.append(idx[n_test:n_test + n_val])
        train_parts.append(idx[n_test + n_val:])
    return (
        np.concatenate(train_parts),
        np.concatenate(val_parts),
        np.concatenate(test_parts),
    )


# ---------------------------------------------------------------------------
# leaf masking and the background probe
# ---------------------------------------------------------------------------
def leaf_mask(rgb):
    """Rough leaf mask from the excess green index.

    Leaf tissue is green or brown and more saturated than the grey backdrop.
    2G - R - B is positive on vegetation and near zero on neutral grey, which
    is enough to measure how much leaf a crop contains. This is a diagnostic,
    not a segmentation method, and it is only used to report how clean the
    background crops are.
    """
    arr = rgb.astype(np.int16)
    excess_green = 2 * arr[..., 1] - arr[..., 0] - arr[..., 2]
    saturation = arr.max(axis=-1) - arr.min(axis=-1)
    return (excess_green > 20) | (saturation > 60)


def corner_crops(rgb, crop, corners=4):
    """Crops from the image corners, which hold backdrop rather than leaf."""
    h, w = rgb.shape[:2]
    boxes = [
        (0, 0),
        (0, w - crop),
        (h - crop, 0),
        (h - crop, w - crop),
    ][:corners]
    return [rgb[y:y + crop, x:x + crop] for y, x in boxes]


def build_cache(frame, image_size, cache_path, mode="full", crop=48, corners=4,
                verbose=True):
    """Decode and resize every image once, caching as a uint8 array.

    Decoding 50,000 JPEGs per epoch dominates runtime otherwise. The cache
    makes each epoch a memory scan, and makes repeated runs comparable.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        if verbose:
            print(f"  using cached {cache_path.name}")
        return np.load(cache_path, mmap_mode="r")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.empty((len(frame), image_size, image_size, 3), dtype=np.uint8)
    leaf_fractions = []
    for i, path in enumerate(frame["path"].to_numpy()):
        with Image.open(path) as handle:
            img = handle.convert("RGB")
            arr = np.asarray(img)
        if mode in ("background", "background_masked"):
            crops = corner_crops(arr, crop, corners)
            leaf_fractions.append(
                float(np.mean([leaf_mask(c).mean() for c in crops]))
            )
            if mode == "background_masked":
                # Corner crops still catch a little leaf, so an objection to the
                # background result is that the leaf is doing the work. Painting
                # every leaf pixel out with the crop's own backdrop colour
                # removes that objection: whatever accuracy survives cannot come
                # from leaf tissue, because none is left.
                painted = []
                for patch in crops:
                    mask = leaf_mask(patch)
                    patch = patch.copy()
                    if mask.all():
                        patch[:] = 0
                    else:
                        backdrop = np.median(patch[~mask], axis=0).astype(np.uint8)
                        patch[mask] = backdrop
                    painted.append(patch)
                crops = painted
            # Tile the corner crops into one square image so the model sees
            # only backdrop, at the same input size as the full-image model.
            side = int(np.ceil(np.sqrt(len(crops))))
            tiled = np.zeros((side * crop, side * crop, 3), dtype=np.uint8)
            for j, patch in enumerate(crops):
                r, c = divmod(j, side)
                tiled[r * crop:(r + 1) * crop, c * crop:(c + 1) * crop] = patch
            arr = tiled
        resized = np.asarray(
            Image.fromarray(arr).resize((image_size, image_size), Image.BILINEAR)
        )
        out[i] = resized
        if verbose and i and i % 5000 == 0:
            print(f"    cached {i:,}/{len(frame):,}", flush=True)

    np.save(cache_path, out)
    if verbose:
        print(f"  wrote {cache_path} ({out.nbytes / 1e9:.2f} GB)")
    if leaf_fractions:
        mean_leaf = float(np.mean(leaf_fractions))
        print(f"  mean leaf pixel fraction inside background crops: {mean_leaf:.3f}")
        np.save(cache_path.with_name(cache_path.stem + "_leaffrac.npy"),
                np.array(leaf_fractions))
    return np.load(cache_path, mmap_mode="r")


class PlantDataset(Dataset):
    """Cached images, normalised per item, with light augmentation."""

    def __init__(self, images, labels, augment=False, seed=0):
        self.images = images
        self.labels = np.asarray(labels)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = np.asarray(self.images[i])
        if self.augment and self.rng.random() < 0.5:
            img = img[:, ::-1]
        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        img = (img - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1)), int(self.labels[i])
