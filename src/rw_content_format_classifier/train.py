"""Fit and evaluate the released title-image-fusion model.

Fits the recipe in `model.py` on the train split only (balanced sample, seed 0), so the
metrics describe exactly the model that `export.py` writes. Each row of val and test is
weighted to the catalog mix (see `model.evaluate_split`).

Output: artifacts/metrics/title-image-fusion-<version>_metrics.json

Run: rwcf-train   (or: python -m rw_content_format_classifier.train)
"""

from __future__ import annotations

import json

import numpy as np

from rw_content_format_classifier.config import (
    BALANCED_PER_CLASS,
    CLASS_NAMES,
    METRICS_DIR,
    MODEL_NAME,
    MODEL_VERSION,
)
from rw_content_format_classifier.model import (
    MODEL_BLOCKS,
    FittedModel,
    evaluate_split,
    fit_model,
    prepare,
)

FINAL_SEED = 0
METRICS_PATH = METRICS_DIR / f"{MODEL_NAME}-{MODEL_VERSION}_metrics.json"


def tabular(setup: dict) -> np.ndarray:
    """Title and pages blocks of every population row, in the order the model expects."""
    return np.hstack([setup["blocks"][k] for k in MODEL_BLOCKS])


def fit_final(setup: dict, seed: int = FINAL_SEED) -> FittedModel:
    return fit_model(
        setup["work"], setup["image"], {k: setup["blocks"][k] for k in MODEL_BLOCKS},
        sampling="balanced", use_image=True, seed=seed,
    )


def evaluate_final(setup: dict, fitted: FittedModel) -> dict:
    """Metrics of the final model on val and test."""
    work, prior = setup["work"], setup["prior"]
    proba = fitted.predict_proba(tabular(setup), setup["image"], prior)
    out = {
        "val": evaluate_split(work, setup["val_mask"], proba, prior, bootstrap=False),
        "test": evaluate_split(work, setup["test_mask"], proba, prior, bootstrap=True),
    }
    return out


def write_metrics(setup: dict, fitted: FittedModel, metrics: dict) -> dict:
    prior = setup["prior"]
    work = setup["work"]
    out = {
        "model": {"name": MODEL_NAME, "version": MODEL_VERSION},
        "population": "train/val/test rows with has_file == 1 and a thumbnail on disk",
        "fit": {
            "split": "train",
            "sampling": "balanced",
            "seed": FINAL_SEED,
            "per_class_cap": BALANCED_PER_CLASS,
            "train_rows": int(len(fitted.train_idx)),
            "blocks": list(MODEL_BLOCKS) + ["image_pca"],
        },
        "rows": {s: int((work["split"] == s).sum()) for s in ("train", "val", "test")},
        "catalog_prior": {CLASS_NAMES[c]: round(float(prior[c]), 4) for c in range(len(CLASS_NAMES))},
        **metrics,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    setup = prepare()
    fitted = fit_final(setup)
    metrics = evaluate_final(setup, fitted)
    write_metrics(setup, fitted, metrics)
    for split, m in metrics.items():
        print(f"{split:11s} n={m['n']:5d} weighted acc {m['weighted_accuracy']:.3f} "
              f"weighted macro-F1 {m['weighted_macro_f1']:.3f}")
    print("Wrote", METRICS_PATH)


if __name__ == "__main__":
    main()
