#!/usr/bin/env python3
"""Check the smoke test found the problems that were planted in the test data.

This is stronger than checking the code ran. The synthetic PCam patches carry
a per-slide tint, so a random split must look better than a slide-held-out
split. The synthetic plant backdrop encodes the class, so a background-only
model must beat chance by a wide margin. If either check fails, the detection
machinery is not working, whatever the code did.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_test")
    args = ap.parse_args()
    results = Path(args.results)
    failures = []

    # ---- experiment 1 ---------------------------------------------------
    pcam_path = results / "pcam" / "results.tsv"
    if not pcam_path.exists():
        failures.append(f"missing {pcam_path}")
    else:
        rows = {r["split"]: r for r in read_tsv(pcam_path)}
        for needed in ("random", "slide"):
            if needed not in rows:
                failures.append(f"pcam: no row for the {needed} split")
        if "random" in rows and "slide" in rows:
            rand_internal = float(rows["random"]["internal_auroc"])
            slide_internal = float(rows["slide"]["internal_auroc"])
            rand_optimism = float(rows["random"]["auroc_optimism"])

            slide_optimism = float(rows["slide"]["auroc_optimism"])

            # The planted per-slide tint predicts the label, but only within a
            # slide, so it is learnable when slides are shared and useless when
            # they are not. The random split must therefore report the higher
            # internal score.
            if rand_internal - slide_internal < 0.10:
                failures.append(
                    f"pcam: random internal AUROC {rand_internal:.3f} barely exceeds "
                    f"slide internal {slide_internal:.3f}; the planted per-slide tint "
                    "was not picked up"
                )
            else:
                print(f"pcam: random internal AUROC {rand_internal:.3f} vs slide "
                      f"internal {slide_internal:.3f} as expected")

            # The whole point: the random split's own estimate is far too
            # optimistic, and the slide split's is roughly honest.
            if rand_optimism - slide_optimism < 0.10:
                failures.append(
                    f"pcam: random optimism {rand_optimism:+.3f} is not clearly worse "
                    f"than slide optimism {slide_optimism:+.3f}; leakage not detected"
                )
            else:
                print(f"pcam: optimism {rand_optimism:+.3f} (random) vs "
                      f"{slide_optimism:+.3f} (slide), leakage detected")

            if abs(slide_optimism) > 0.20:
                failures.append(
                    f"pcam: slide split optimism {slide_optimism:+.3f} is large, so the "
                    "slide-held-out estimate is not behaving as an honest one"
                )

    # ---- experiment 2 ---------------------------------------------------
    plant_path = results / "plant" / "results.tsv"
    if not plant_path.exists():
        failures.append(f"missing {plant_path}")
    else:
        rows = {r["model"]: r for r in read_tsv(plant_path)}
        for needed in ("full", "background"):
            if needed not in rows:
                failures.append(f"plant: no row for the {needed} model")
        if "background" in rows:
            bg = float(rows["background"]["test_accuracy"])
            chance = float(rows["background"]["chance_accuracy"])
            # The backdrop encodes the class outright, so this should be easy.
            if bg < max(3 * chance, 0.5):
                failures.append(
                    f"plant: background-only accuracy {bg:.3f} against chance "
                    f"{chance:.3f}; the planted backdrop shortcut was not found"
                )
            else:
                print(f"plant: background-only accuracy {bg:.3f} against chance "
                      f"{chance:.3f}, shortcut detected")
        if "full" in rows:
            full = float(rows["full"]["test_accuracy"])
            if full < 0.5:
                failures.append(
                    f"plant: whole-image accuracy {full:.3f} is too low for the "
                    "training loop to be working"
                )
            else:
                print(f"plant: whole-image accuracy {full:.3f}")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
