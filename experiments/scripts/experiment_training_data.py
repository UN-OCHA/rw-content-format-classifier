"""Experiment 2: which training rows should the v1 model learn from?

Arms (all: v1 recipe, blink title, page bins, aspect, frozen MobileNet PCA 64, logistic
regression C=1, prior correction; evaluation rows are the same val and test rows):
  classified_only     classified rows only (pre-edit titles, same origin as val and test),
                      capped at 3000 per format (fewer for rare formats)
  pool_only           all other train rows (catalog, unclassified, pdf-render; corrupted titles),
                      capped at 3000 per format
  both_v1             v1 as built: all train rows, capped at 3000 per format
  both_size_matched   all train rows, per-format counts matched to classified_only

Protocol: seeds 0, 1, 2. Val decides (mean catalog-weighted log loss; same rule as Experiment 1).
Test is reported once, after the decision, for all arms.

Output: artifacts/metrics/experiment_training_data.json

Run: PYTHONPATH=src:experiments python experiments/scripts/experiment_training_data.py
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rw_content_format_classifier.config import BALANCED_PER_CLASS, CLASS_NAMES, METRICS_DIR
from rw_content_format_classifier.model import (
    apply_prior_correction,

    eval_weights,
    prepare,
    weighted_metrics,
)

K = len(CLASS_NAMES)
SEEDS = (0, 1, 2)


def pick_rows(y: np.ndarray, train_pos: np.ndarray, cap: int | None, per_class_counts, seed: int) -> np.ndarray:
    """Rows from train_pos, without replacement, per format.

    Each format contributes min(target, available) rows, where target is `per_class_counts[c]`
    if given, otherwise `cap`.
    """
    rng = np.random.default_rng(seed)
    picked = []
    for c in range(K):
        pos = train_pos[y[train_pos] == c]
        target = int(per_class_counts[c]) if per_class_counts is not None else int(cap)
        picked.append(rng.choice(pos, size=min(target, len(pos)), replace=False))
    return np.sort(np.concatenate(picked))


def fit_predict(setup: dict, idx: np.ndarray, seed: int) -> np.ndarray:
    work, prior = setup["work"], setup["prior"]
    y = work["label_index"].astype(int).to_numpy()
    share = np.bincount(y[idx], minlength=K) / len(idx)
    image = PCA(n_components=64, random_state=seed).fit(setup["image"][idx]).transform(setup["image"])
    x = np.hstack([setup["blocks"]["title"], setup["blocks"]["pages"], setup["blocks"]["aspect"], image])
    scaler = StandardScaler().fit(x[idx])
    xs = scaler.transform(x)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(xs[idx], y[idx])
    if not np.array_equal(clf.classes_, np.arange(K)):
        raise RuntimeError("training sample is missing a format")
    return apply_prior_correction(clf.predict_proba(xs), share, prior)


def score(setup: dict, proba: np.ndarray, split: str) -> dict:
    mask = (setup["work"]["split"] == split).to_numpy()
    y = setup["work"].loc[mask, "label_index"].astype(int).to_numpy()
    p = proba[mask]
    w = eval_weights(y, setup["prior"])
    logloss = float(-(w * np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))).sum() / w.sum())
    m = weighted_metrics(y, p.argmax(1), w)
    return {"logloss": round(logloss, 4), "accuracy": m["weighted_accuracy"], "macro_f1": m["weighted_macro_f1"]}


def main() -> None:
    setup = prepare()
    work = setup["work"]
    y = work["label_index"].astype(int).to_numpy()
    train_pos = np.flatnonzero((work["split"] == "train").to_numpy())
    is_classified = work["in_classified"].to_numpy(dtype=bool)
    classified_pos = train_pos[is_classified[train_pos]]
    other_pos = train_pos[~is_classified[train_pos]]
    classified_counts = np.bincount(y[classified_pos], minlength=K)
    print("classified train rows per format:", dict(zip(CLASS_NAMES, classified_counts.tolist())))
    print("non-classified train rows:", len(other_pos))

    arms = {
        "classified_only": lambda s: pick_rows(y, classified_pos, None, classified_counts, s),
        "pool_only": lambda s: pick_rows(y, other_pos, BALANCED_PER_CLASS, None, s),
        "both_v1": lambda s: pick_rows(y, train_pos, BALANCED_PER_CLASS, None, s),
        "both_size_matched": lambda s: pick_rows(y, train_pos, None, classified_counts, s),
    }

    probs = {}
    sizes = {}
    for name, make in arms.items():
        probs[name] = {}
        for seed in SEEDS:
            idx = make(seed)
            sizes.setdefault(name, len(idx))
            probs[name][seed] = fit_predict(setup, idx, seed)
            print(f"{name} seed {seed} done (n={len(idx)})", flush=True)

    val = {}
    for name in arms:
        per_seed = [score(setup, probs[name][s], "val") for s in SEEDS]
        val[name] = {m: round(float(np.mean([r[m] for r in per_seed])), 4) for m in ("logloss", "accuracy", "macro_f1")}
        val[name]["per_seed"] = per_seed
    chosen = min(arms, key=lambda n: val[n]["logloss"])

    test = {}
    for name in arms:
        per_seed = [score(setup, probs[name][s], "test") for s in SEEDS]
        test[name] = {m: round(float(np.mean([r[m] for r in per_seed])), 4) for m in ("logloss", "accuracy", "macro_f1")}
        test[name]["per_seed"] = per_seed

    results = {
        "protocol": "val decides (mean log loss, seeds 0-2); test reported once after the decision",
        "classified_train_per_format": dict(zip(CLASS_NAMES, classified_counts.tolist())),
        "train_rows_per_arm": sizes,
        "val": val,
        "chosen_on_val": chosen,
        "test": test,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "experiment_training_data.json"
    path.write_text(json.dumps(results, indent=2))

    print("\nVAL (mean over seeds 0-2)")
    for name in arms:
        v = val[name]
        print(f"  {name:20s} n={sizes[name]:6d} logloss {v['logloss']:.4f}  acc {v['accuracy']:.3f}  mF1 {v['macro_f1']:.3f}")
    print(f"chosen on val: {chosen}")
    print("TEST (mean over seeds 0-2)")
    for name in arms:
        t = test[name]
        print(f"  {name:20s} logloss {t['logloss']:.4f}  acc {t['accuracy']:.3f}  mF1 {t['macro_f1']:.3f}")
    print("Wrote", path)


if __name__ == "__main__":
    main()
