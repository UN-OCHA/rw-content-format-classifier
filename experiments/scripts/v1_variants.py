"""Ablation table for the title-image-fusion recipe (formerly "simple model v1").

Fits the released recipe and its variants (with aspect ratio, without prior correction,
without image, without title, natural instead of balanced sampling) on three balanced seeds and
scores them on val and test with catalog weights. A reference row that always predicts the
catalog's most common format is scored the same way.

Output: artifacts/metrics/title-image-fusion_variants.json

Run: PYTHONPATH=src:experiments python experiments/scripts/v1_variants.py
"""

from __future__ import annotations

import json

import numpy as np

from rw_content_format_classifier.config import (
    BALANCED_PER_CLASS,
    BALANCED_SEEDS,
    CLASS_NAMES,
    METRICS_DIR,
)
from rw_content_format_classifier.model import MODEL_BLOCKS, evaluate_split, fit_variant, prepare

K = len(CLASS_NAMES)
OUTPUT = METRICS_DIR / "title-image-fusion_variants.json"

WITH_ASPECT = ("title", "pages", "aspect")  # the earlier recipe, kept as a comparison row

VARIANTS = [
    dict(name="balanced_full", sampling="balanced", blocks=MODEL_BLOCKS, image=True, correct=True),
    dict(name="balanced_full_with_aspect", sampling="balanced", blocks=WITH_ASPECT, image=True, correct=True),
    dict(name="balanced_full_no_correction", sampling="balanced", blocks=MODEL_BLOCKS, image=True, correct=False),
    dict(name="balanced_no_image", sampling="balanced", blocks=MODEL_BLOCKS, image=False, correct=True),
    dict(name="balanced_no_title", sampling="balanced", blocks=("pages",), image=True, correct=True),
    dict(name="natural_full", sampling="natural", blocks=MODEL_BLOCKS, image=True, correct=True),
    dict(name="natural_full_no_correction", sampling="natural", blocks=MODEL_BLOCKS, image=True, correct=False),
]


def main() -> None:
    setup = prepare()
    work, image, blocks, prior = setup["work"], setup["image"], setup["blocks"], setup["prior"]
    dropped = setup["dropped"]
    val_mask, test_mask = setup["val_mask"], setup["test_mask"]

    results = []
    for spec in VARIANTS:
        seeds = BALANCED_SEEDS if spec["sampling"] == "balanced" else (0,)
        per_seed = []
        for seed in seeds:
            print(f"-> {spec['name']} seed {seed}", flush=True)
            b = {k: blocks[k] for k in spec["blocks"]}
            proba, share, n_train = fit_variant(
                work, image, b, sampling=spec["sampling"], use_image=spec["image"],
                seed=seed, prior=prior, correct=spec["correct"],
            )
            entry = {
                "seed": seed,
                "train_rows": int(n_train),
                "train_share": {CLASS_NAMES[c]: round(float(share[c]), 4) for c in range(K)},
                "val": evaluate_split(work, val_mask, proba, prior, bootstrap=False),
                "test": evaluate_split(work, test_mask, proba, prior, bootstrap=seed == seeds[0]),
            }
            per_seed.append(entry)
        results.append({"variant": spec["name"], "features": {k: spec[k] for k in ("sampling", "blocks", "image", "correct")},
                        "per_seed": per_seed})

    # Reference row, scored with the same catalog weights.
    majority = np.tile(prior, (len(work), 1))  # predicts the catalog's most common format everywhere
    results.append({"variant": "majority_catalog_format",
                    "per_seed": [{"seed": None,
                                  "val": evaluate_split(work, val_mask, majority, prior, bootstrap=False),
                                  "test": evaluate_split(work, test_mask, majority, prior, bootstrap=False)}]})

    out = {
        "population": "train/val/test rows with has_file == 1 and a thumbnail on disk",
        "dropped_no_file_rows": dropped,
        "rows": {s: int((work["split"] == s).sum()) for s in ("train", "val", "test")},
        "balanced_per_class_cap": BALANCED_PER_CLASS,
        "prior_source": "artifacts/metrics/format_prior_recent.json (catalog, reports with a file, last 12 full months)",
        "catalog_prior": {CLASS_NAMES[c]: round(float(prior[c]), 4) for c in range(K)},
        "results": results,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=2))
    print_summary(results)
    print("Wrote", OUTPUT)


def print_summary(results: list[dict]) -> None:
    print(f"\n{'variant':36s} {'test wAcc':>10s} {'test wMacroF1':>14s} {'val wAcc':>9s} {'val wMacroF1':>13s}")
    for r in results:
        def mean(split, key):
            vals = [s[split][key] for s in r["per_seed"]]
            return float(np.mean(vals))
        print(f"{r['variant']:36s} {mean('test','weighted_accuracy'):10.3f} {mean('test','weighted_macro_f1'):14.3f} "
              f"{mean('val','weighted_accuracy'):9.3f} {mean('val','weighted_macro_f1'):13.3f}")


if __name__ == "__main__":
    main()
