"""Near-duplicate detection, to measure how much a random split leaks.

If the same photograph, or a crop or rotation of it, appears in both training
and test, then test accuracy partly measures memorisation. Average hashing is
a cheap way to count how often that happens: it reduces each image to a 64 bit
fingerprint, and near-identical images produce fingerprints a few bits apart.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image


def average_hash(path, size=8):
    """64 bit perceptual hash: downscale to 8x8 grey, threshold at the mean."""
    with Image.open(path) as handle:
        img = handle.convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    bits = (arr > arr.mean()).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a, b):
    return bin(a ^ b).count("1")


def hash_frame(frame, size=8, verbose=True):
    """Add a hash column to an image index."""
    hashes = []
    for i, path in enumerate(frame["path"].to_numpy()):
        hashes.append(average_hash(path, size))
        if verbose and i and i % 10000 == 0:
            print(f"    hashed {i:,}/{len(frame):,}", flush=True)
    out = frame.copy()
    out["ahash"] = hashes
    return out


def group_near_duplicates(hashes, max_distance=4):
    """Group indices whose hashes are within max_distance bits.

    Exact matches are grouped first, which is cheap. Only the distinct hash
    values are then compared pairwise, which keeps this tractable: tens of
    thousands of images usually collapse to far fewer unique hashes.
    """
    by_hash = defaultdict(list)
    for index, value in enumerate(hashes):
        by_hash[value].append(index)

    unique = list(by_hash)
    parent = {value: value for value in unique}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if max_distance > 0:
        for i, a in enumerate(unique):
            for b in unique[i + 1:]:
                if hamming(a, b) <= max_distance:
                    union(a, b)

    groups = defaultdict(list)
    for value, indices in by_hash.items():
        groups[find(value)].extend(indices)
    return list(groups.values())


def leakage_report(frame, train_idx, test_idx, groups):
    """How many test images have a near-duplicate on the training side."""
    position = {}
    for group_id, members in enumerate(groups):
        for member in members:
            position[member] = group_id

    train_groups = {position[i] for i in train_idx if i in position}
    affected = [i for i in test_idx if position.get(i) in train_groups]

    multi = [g for g in groups if len(g) > 1]
    return {
        "images": len(frame),
        "duplicate_groups": len(multi),
        "images_in_a_duplicate_group": sum(len(g) for g in multi),
        "largest_group": max((len(g) for g in groups), default=0),
        "test_images": len(test_idx),
        "test_images_with_a_training_near_duplicate": len(affected),
        "test_leakage_pct": round(100.0 * len(affected) / max(len(test_idx), 1), 2),
    }
