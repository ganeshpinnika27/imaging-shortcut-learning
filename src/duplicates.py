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


def group_near_duplicates(hashes, max_distance=4, bands=8, max_bucket=400):
    """Group indices whose hashes are within max_distance bits.

    Comparing every pair of distinct hashes is quadratic, and with tens of
    thousands of unique hashes that is billions of comparisons. Instead the
    64 bit hash is cut into `bands` equal slices and candidates are only
    compared when they match exactly on at least one slice.

    That loses nothing as long as `max_distance` is below `bands`: by the
    pigeonhole principle, two hashes differing in at most `bands - 1` bits must
    agree completely on at least one slice. With 8 bands this covers distances
    up to 7, and the default distance is 4.
    """
    if max_distance >= bands:
        raise ValueError(
            f"max_distance {max_distance} needs more than {bands} bands to be exact"
        )

    values = np.asarray(hashes, dtype=np.uint64)
    unique, inverse = np.unique(values, return_inverse=True)

    parent = np.arange(len(unique))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if max_distance > 0 and len(unique) > 1:
        width = 64 // bands
        mask = np.uint64((1 << width) - 1)
        for band in range(bands):
            key = (unique >> np.uint64(band * width)) & mask
            order = np.argsort(key, kind="stable")
            sorted_key = key[order]
            boundaries = np.flatnonzero(
                np.concatenate(([True], sorted_key[1:] != sorted_key[:-1]))
            )
            ends = np.concatenate((boundaries[1:], [len(sorted_key)]))
            for start, end in zip(boundaries, ends):
                members = order[start:end]
                # A pathologically large bucket means that slice is
                # uninformative; other bands will still catch real pairs.
                if len(members) < 2 or len(members) > max_bucket:
                    continue
                block = unique[members]
                distances = np.bitwise_count(block[:, None] ^ block[None, :])
                rows, cols = np.nonzero(np.triu(distances <= max_distance, 1))
                for i, j in zip(rows, cols):
                    union(int(members[i]), int(members[j]))

    groups = defaultdict(list)
    for position, unique_index in enumerate(inverse):
        groups[find(int(unique_index))].append(position)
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
