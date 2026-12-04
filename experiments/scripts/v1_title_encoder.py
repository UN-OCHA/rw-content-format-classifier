"""v1 recipe with potion-multilingual-128M titles instead of blink.

Same rows, splits, catalog prior, balanced sample (per class cap and seeds), image PCA 64 and
prior correction as v1. Only the title encoder changes. Aspect ratio is not used (v1 recipe).

Reads: data/embeddings (cached blink and potion title matrices).
Writes: artifacts/metrics/v1_title_encoder.json

Decision rule: validation decides. Test is reported too, but it is not used to choose the encoder.

Run: PYTHONPATH=src:experiments python experiments/scripts/v1_title_encoder.py
"""

from __future__ import annotations

import json

import numpy as np

from rw_content_format_classifier.config import BALANCED_SEEDS, CLASS_NAMES, METRICS_DIR
from rw_content_format_classifier.model import (
    MODEL_BLOCKS,
    eval_weights,
    evaluate_split,
    fit_variant,
    prepare,
)

ENCODERS = ("blink", "potion")
N_BOOT = 1000


def paired_diff(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, w: np.ndarray) -> dict:
    """Weighted accuracy of A minus B on the same rows, with a row-bootstrap 95% interval."""
    ca = (pred_a == y).astype(float)
    cb = (pred_b == y).astype(float)
    point = float(np.sum(w * (ca - cb)) / np.sum(w))
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        draws.append(np.sum(w[idx] * (ca[idx] - cb[idx])) / np.sum(w[idx]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"diff": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def mean_of(rows: list[dict], split: str, key: str) -> float:
    return float(np.mean([r[split][key] for r in rows]))


def main() -> None:
    setup = prepare(title_keys=ENCODERS)
    work, prior, image = setup["work"], setup["prior"], setup["image"]
    y_all = work["label_index"].astype(int).to_numpy()
    masks = {"val": setup["val_mask"], "test": setup["test_mask"]}

    dims = {enc: setup["titles"][enc].shape[1] for enc in ENCODERS}
    runs: dict[str, list[dict]] = {}
    for enc in ENCODERS:
        blocks = {"title": setup["titles"][enc], "pages": setup["blocks"]["pages"]}
        per_seed = []
        for seed in BALANCED_SEEDS:
            print(f"-> {enc} seed {seed}", flush=True)
            proba, _, _ = fit_variant(
                work, image, {k: blocks[k] for k in MODEL_BLOCKS}, sampling="balanced", use_image=True,
                seed=seed, prior=prior, correct=True,
            )
            entry = {"seed": seed, "pred": proba.argmax(axis=1)}
            for split, mask in masks.items():
                entry[split] = evaluate_split(work, mask, proba, prior, bootstrap=False)
            per_seed.append(entry)
        runs[enc] = per_seed

    # Sanity check: the blink run should reproduce the saved v1 (balanced_full) numbers.
    saved = json.loads((METRICS_DIR / "title-image-fusion_variants.json").read_text())
    saved_v1 = next(r for r in saved["results"] if r["variant"] == "balanced_full")
    saved_val = [s["val"]["weighted_accuracy"] for s in saved_v1["per_seed"]]
    blink_val = [r["val"]["weighted_accuracy"] for r in runs["blink"]]
    reproduces = bool(np.allclose(saved_val, blink_val, atol=1e-4))

    summary = {}
    for enc in ENCODERS:
        summary[enc] = {
            "title_dim": dims[enc],
            **{f"{split}_{key}": round(mean_of(runs[enc], split, key), 4)
               for split in masks for key in ("weighted_accuracy", "weighted_macro_f1")},
            "per_seed_val_acc": [r["val"]["weighted_accuracy"] for r in runs[enc]],
            "per_seed_test_acc": [r["test"]["weighted_accuracy"] for r in runs[enc]],
        }

    # Paired comparison potion minus blink, per seed and split (same rows, same seed).
    paired = {}
    for split, mask in masks.items():
        y = y_all[mask]
        w = eval_weights(y, prior)
        per_seed = []
        for b_run, p_run in zip(runs["blink"], runs["potion"]):
            d = paired_diff(y, p_run["pred"][mask], b_run["pred"][mask], w)
            per_seed.append({"seed": b_run["seed"], **d})
        paired[split] = {
            "per_seed": per_seed,
            "mean_diff": round(float(np.mean([p["diff"] for p in per_seed])), 4),
        }

    # Rows where the two encoders disagree on val, for a direct view.
    val_mask = masks["val"]
    flips = {"changed_val_predictions": 0}
    changed = np.zeros(int(val_mask.sum()), dtype=bool)
    for b_run, p_run in zip(runs["blink"], runs["potion"]):
        changed |= b_run["pred"][val_mask] != p_run["pred"][val_mask]
    flips["changed_val_predictions"] = int(changed.sum())
    flips["val_rows"] = int(val_mask.sum())

    out = {
        "recipe": "v1 (balanced, prior correction, PCA 64 image, pages, no aspect); only the title encoder differs",
        "encoders": {enc: f"minishlab/{enc}" for enc in ENCODERS},
        "seeds": list(BALANCED_SEEDS),
        "blink_reproduces_saved_v1_val": reproduces,
        "summary": summary,
        "potion_minus_blink": paired,
        "prediction_changes": flips,
        "class_names": CLASS_NAMES,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "v1_title_encoder.json"
    path.write_text(json.dumps(out, indent=2))

    print(f"\nblink reproduces saved v1 val accuracy: {reproduces}")
    print(f"{'encoder':8s} {'dim':>4s} {'val wAcc':>9s} {'val wF1':>8s} {'test wAcc':>10s} {'test wF1':>9s}")
    for enc in ENCODERS:
        s = summary[enc]
        print(f"{enc:8s} {s['title_dim']:4d} {s['val_weighted_accuracy']:9.3f} {s['val_weighted_macro_f1']:8.3f} "
              f"{s['test_weighted_accuracy']:10.3f} {s['test_weighted_macro_f1']:9.3f}")
    print("\npotion minus blink (weighted accuracy, 95% row-bootstrap CI per seed):")
    for split in masks:
        for p in paired[split]["per_seed"]:
            print(f"  {split:10s} seed {p['seed']}: {p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]")
        print(f"  {split:10s} mean: {paired[split]['mean_diff']:+.4f}")
    print(f"\nval predictions changed by the encoder (any seed): {flips['changed_val_predictions']} of {flips['val_rows']}")
    print("Wrote", path)


if __name__ == "__main__":
    main()
