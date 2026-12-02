"""PatchCamelyon loading and, importantly, the two ways of splitting it.

PCam patches come from whole slide images (WSIs). Patches from one slide share
a patient, a scanner, a staining batch and often overlapping tissue. A random
patch split therefore puts near-identical patches in both training and
validation, which is the leakage this experiment measures.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ImageNet statistics, because the backbone is pretrained on ImageNet.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_meta(pcam_dir, split):
    """Metadata for one split, including the source slide of every patch."""
    path = Path(pcam_dir) / f"{split}_meta.csv"
    meta = pd.read_csv(path)
    meta = meta.rename(columns={meta.columns[0]: "patch_index"})
    return meta


def read_labels(pcam_dir, split):
    """Labels as a flat array of 0 and 1."""
    path = Path(pcam_dir) / f"{split}_y.h5"
    with h5py.File(path, "r") as fh:
        y = fh["y"][:]
    return y.reshape(-1).astype(np.int64)


def count_patches(pcam_dir, split):
    with h5py.File(Path(pcam_dir) / f"{split}_x.h5", "r") as fh:
        return fh["x"].shape[0]


def load_images(pcam_dir, split, indices, chunk=4096, verbose=True):
    """Read the given patch indices into memory as a uint8 array.

    Random single-row access into an HDF5 file is slow, so indices are sorted
    and read in contiguous blocks, then restored to the requested order.
    """
    indices = np.asarray(indices)
    order = np.argsort(indices)
    sorted_idx = indices[order]
    path = Path(pcam_dir) / f"{split}_x.h5"
    with h5py.File(path, "r") as fh:
        dset = fh["x"]
        out = np.empty((len(sorted_idx), *dset.shape[1:]), dtype=np.uint8)
        for start in range(0, len(sorted_idx), chunk):
            block = sorted_idx[start:start + chunk]
            out[start:start + len(block)] = dset[block]
            if verbose and start and start % (chunk * 10) == 0:
                print(f"    read {start:,}/{len(sorted_idx):,}", flush=True)
    # Undo the sort so out[i] corresponds to indices[i].
    restore = np.empty(len(order), dtype=np.int64)
    restore[order] = np.arange(len(order))
    return out[restore]


# ---------------------------------------------------------------------------
# the two splits
# ---------------------------------------------------------------------------
def split_random(n, val_fraction, seed):
    """Shuffle patches and cut. The standard, and the one that leaks."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    return perm[n_val:], perm[:n_val]


def split_by_slide(meta, val_fraction, seed):
    """Hold out whole slides, so no slide contributes to both sides.

    Slides are shuffled and taken into the validation set until it reaches the
    requested fraction of patches, which keeps the split sizes comparable to
    the random split so the two are fairly comparable.
    """
    rng = np.random.default_rng(seed)
    slides = meta["wsi"].to_numpy()
    unique = np.unique(slides)
    rng.shuffle(unique)

    target = int(round(len(meta) * val_fraction))
    val_slides, taken = [], 0
    counts = meta["wsi"].value_counts()
    for slide in unique:
        if taken >= target:
            break
        val_slides.append(slide)
        taken += int(counts[slide])

    is_val = np.isin(slides, val_slides)
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    return train_idx, val_idx, sorted(val_slides)


def subsample_indices(n, k, seed):
    if k is None or k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
class PCamDataset(Dataset):
    """Patches held in memory as uint8, converted and normalised per item.

    Augmentation is restricted to flips and 90 degree rotations, which are the
    transformations a pathology patch is genuinely invariant to: there is no
    canonical orientation for tissue under a microscope.
    """

    def __init__(self, images, labels, augment=False, seed=0):
        assert len(images) == len(labels)
        self.images = images
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.augment:
            if self.rng.random() < 0.5:
                img = img[:, ::-1]
            if self.rng.random() < 0.5:
                img = img[::-1, :]
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k)
        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        img = (img - MEAN) / STD
        tensor = torch.from_numpy(img.transpose(2, 0, 1))
        return tensor, int(self.labels[i])


def describe_split(name, meta, train_idx, val_idx):
    """Print, and return, the facts that make the comparison interpretable."""
    train_slides = set(meta["wsi"].to_numpy()[train_idx])
    val_slides = set(meta["wsi"].to_numpy()[val_idx])
    shared = train_slides & val_slides
    info = {
        "split": name,
        "train_patches": len(train_idx),
        "val_patches": len(val_idx),
        "train_slides": len(train_slides),
        "val_slides": len(val_slides),
        "slides_in_both": len(shared),
    }
    print(f"  {name}: {len(train_idx):,} train / {len(val_idx):,} val patches, "
          f"{len(train_slides)} train slides, {len(val_slides)} val slides, "
          f"{len(shared)} slides appear in both")
    return info
