#!/usr/bin/env python3
"""Grad-CAM for the plant classifier, and a measurement taken from it.

A background-only model scoring above chance proves a shortcut is available.
Grad-CAM asks the complementary question: when the whole-image model makes its
prediction, how much of its attention actually falls on the leaf?

The answer is reported as the share of attention mass landing on background
pixels, using the same leaf mask as the background probe. That turns a picture
into a number.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_plant as dpl
from common import load_config, save_json, save_table, set_seed
from model import build_model


class GradCAM:
    """Class activation mapping from the last convolutional block.

    Gradients of the predicted class with respect to the final feature maps
    give each channel an importance weight. The weighted sum of those maps,
    with negatives clipped, is where the evidence for that class was found.
    """

    def __init__(self, net, layer):
        self.net = net
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, images, class_index=None):
        self.net.zero_grad(set_to_none=True)
        logits = self.net(images)
        if class_index is None:
            class_index = logits.argmax(dim=1)
        selected = logits.gather(1, class_index[:, None]).sum()
        selected.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear",
                            align_corners=False)
        cam = cam.squeeze(1)
        # Normalise each map to 0..1 so maps are comparable between images.
        flat = cam.flatten(1)
        lo = flat.min(dim=1).values[:, None, None]
        hi = flat.max(dim=1).values[:, None, None]
        return ((cam - lo) / (hi - lo + 1e-8)).cpu().numpy(), class_index.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-images", type=int, default=400,
                    help="how many test images to measure attention on")
    ap.add_argument("--n-examples", type=int, default=8,
                    help="how many to save as pictures")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pl = cfg["plant"]
    set_seed(cfg["seed"])
    outdir = Path(cfg["paths"]["results"]) / "plant"
    cache_dir = Path(cfg["paths"]["results"]).parent / "data" / "cache"

    weights_path = outdir / "model_full.pt"
    if not weights_path.exists():
        raise SystemExit(f"no trained model at {weights_path}; run train_plant.py first")

    root = dpl.find_dataset_root(cfg["paths"]["plant"])
    frame = dpl.index_images(root)
    n_classes = int(frame["label"].nunique())
    test_index = np.load(outdir / "test_index.npy")

    cache = cache_dir / f"plant_full_{pl['image_size']}.npy"
    images_all = dpl.build_cache(frame, pl["image_size"], cache, mode="full")

    # Grad-CAM needs gradients, and backward hooks are most reliable on CPU.
    device = torch.device("cpu")
    net = build_model(pl["arch"], num_classes=n_classes, pretrained=False)
    net.load_state_dict(torch.load(weights_path, map_location=device))
    net = net.to(device).eval()
    cam_engine = GradCAM(net, net.layer4)

    rng = np.random.default_rng(cfg["seed"])
    chosen = rng.choice(test_index, size=min(args.n_images, len(test_index)),
                        replace=False)

    print(f"measuring attention on {len(chosen)} test images")
    rows = []
    saved_examples = []
    batch = 32
    for start in range(0, len(chosen), batch):
        block = chosen[start:start + batch]
        raw = np.stack([np.asarray(images_all[i]) for i in block])
        tensor = torch.from_numpy(
            ((raw.astype(np.float32) / 255.0 - dpl.MEAN) / dpl.STD).transpose(0, 3, 1, 2)
        )
        cams, predicted = cam_engine(tensor)

        for j, image_index in enumerate(block):
            mask = dpl.leaf_mask(raw[j])
            cam = cams[j]
            total = cam.sum()
            off_leaf = float(cam[~mask].sum() / total) if total > 0 else float("nan")
            rows.append(
                {
                    "image_index": int(image_index),
                    "class_name": frame["class_name"].iloc[image_index],
                    "true_label": int(frame["label"].iloc[image_index]),
                    "predicted_label": int(predicted[j]),
                    "leaf_pixel_fraction": round(float(mask.mean()), 4),
                    "attention_off_leaf": round(off_leaf, 4),
                }
            )
            if len(saved_examples) < args.n_examples and start == 0:
                saved_examples.append((raw[j], cam, mask,
                                       frame["class_name"].iloc[image_index]))
        if start and start % (batch * 4) == 0:
            print(f"  {start}/{len(chosen)}", flush=True)

    save_table(rows, outdir / "attention.tsv")

    off = np.array([r["attention_off_leaf"] for r in rows if np.isfinite(r["attention_off_leaf"])])
    leafpx = np.array([r["leaf_pixel_fraction"] for r in rows])
    summary = {
        "images_measured": len(off),
        "mean_leaf_pixel_fraction": round(float(leafpx.mean()), 4),
        "mean_attention_off_leaf": round(float(off.mean()), 4),
        "median_attention_off_leaf": round(float(np.median(off)), 4),
        # If attention were spread evenly, the share landing off the leaf would
        # just equal the share of pixels that are background. Comparing against
        # that is what makes the number interpretable.
        "expected_if_attention_were_uniform": round(float(1 - leafpx.mean()), 4),
        "images_with_most_attention_off_leaf": int((off > 0.5).sum()),
        "pct_images_majority_attention_off_leaf": round(100.0 * float((off > 0.5).mean()), 2),
    }
    save_json(summary, outdir / "attention_summary.json")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    np.save(outdir / "cam_examples.npy",
            np.array([e[0] for e in saved_examples], dtype=np.uint8))
    np.save(outdir / "cam_maps.npy",
            np.array([e[1] for e in saved_examples], dtype=np.float32))
    with open(outdir / "cam_labels.txt", "w") as fh:
        fh.write("\n".join(e[3] for e in saved_examples) + "\n")
    print(f"  saved {len(saved_examples)} example maps")


if __name__ == "__main__":
    main()
