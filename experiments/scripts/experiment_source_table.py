"""Experiment 1: does source information help v1? (point-in-time source table vs source ID)

Arms (all: balanced 3k-per-format training sample, blink title, page bins, aspect,
frozen MobileNet PCA 64, logistic regression C=1, prior correction):
  A  v1 baseline                                  (no source information)
  B  + source table, one-year half-life           (11 shares, log count, unseen flag)
  C  + source ID one-hot (sources with >= 5 train rows, plus UNK)
  D  + source table, no decay                     (equal weights on all earlier reports)

Protocol: each arm is fitted for seeds 0, 1, 2. Val decides (mean catalog-weighted log loss
over 11 formats, with paired differences against A). Test is reported once, after the decision,
for all arms.

Output: artifacts/metrics/experiment_source_table.json

Run: PYTHONPATH=src:experiments python experiments/scripts/experiment_source_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rwcf_experiments.evaluate import accuracy, macro_f1, paired_ci  # noqa: E402

from rw_content_format_classifier.config import BALANCED_PER_CLASS, CLASS_NAMES, METRICS_DIR  # noqa: E402
from rw_content_format_classifier.side_features import SideFeatures  # noqa: E402
from rw_content_format_classifier.model import (  # noqa: E402
    apply_prior_correction,
    balanced_index,
    eval_weights,
    prepare,
    weighted_metrics,
)
from rwcf_experiments.source_table import SourceTable, load_catalog  # noqa: E402

K = len(CLASS_NAMES)
SEEDS = (0, 1, 2)


def fit_predict(setup: dict, extra: np.ndarray | None, seed: int) -> np.ndarray:
    work, prior = setup["work"], setup["prior"]
    y = work["label_index"].astype(int).to_numpy()
    train_pos = np.flatnonzero((work["split"] == "train").to_numpy())
    idx = train_pos[balanced_index(y[train_pos], BALANCED_PER_CLASS, seed)]
    share = np.bincount(y[idx], minlength=K) / len(idx)

    image = PCA(n_components=64, random_state=seed).fit(setup["image"][idx]).transform(setup["image"])
    blocks = [setup["titles"]["blink"], setup["blocks"]["pages"], setup["blocks"]["aspect"], image]
    if extra is not None:
        blocks.append(extra)
    x = np.hstack(blocks)
    scaler = StandardScaler().fit(x[idx])
    xs = scaler.transform(x)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(xs[idx], y[idx])
    return apply_prior_correction(clf.predict_proba(xs), share, prior)


def score(setup: dict, proba: np.ndarray, split: str) -> dict:
    mask = (setup["work"]["split"] == split).to_numpy()
    y = setup["work"].loc[mask, "label_index"].astype(int).to_numpy()
    p = proba[mask]
    w = eval_weights(y, setup["prior"])
    logloss = float(-(w * np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))).sum() / w.sum())
    m = weighted_metrics(y, p.argmax(1), w)
    return {"logloss": round(logloss, 4), "accuracy": m["weighted_accuracy"], "macro_f1": m["weighted_macro_f1"]}


def pred_arrays(setup: dict, proba: np.ndarray, split: str):
    mask = (setup["work"]["split"] == split).to_numpy()
    y = setup["work"].loc[mask, "label_index"].astype(int).to_numpy()
    return y, proba[mask].argmax(1), eval_weights(y, setup["prior"])


def main() -> None:
    setup = prepare()
    work = setup["work"]
    catalog = load_catalog()
    decayed = SourceTable(catalog).features(work["source_id"], work["date_utc"]).to_numpy()
    no_decay = SourceTable(catalog, half_life_days=float("inf")).features(work["source_id"], work["date_utc"]).to_numpy()
    side = SideFeatures().fit(work)
    source_id_onehot = side.transform(work, groups=("source",))

    arms = {
        "A_v1_baseline": None,
        "B_source_table_decay": decayed,
        "C_source_id_onehot": source_id_onehot,
        "D_source_table_no_decay": no_decay,
    }
    results = {"protocol": "val decides (seeds 0-2); test reported once after the decision",
               "arms": {k: ("none" if v is None else f"{v.shape[1]} features") for k, v in arms.items()},
               "seeds": list(SEEDS), "runs": {}}

    probs = {}
    for name, extra in arms.items():
        probs[name] = {}
        for seed in SEEDS:
            p = fit_predict(setup, extra, seed)
            probs[name][seed] = p
            print(f"{name} seed {seed} done", flush=True)

    # Val: mean metrics and paired differences against A.
    val = {}
    for name in arms:
        per_seed = [score(setup, probs[name][s], "val") for s in SEEDS]
        val[name] = {m: round(float(np.mean([r[m] for r in per_seed])), 4) for m in ("logloss", "accuracy", "macro_f1")}
        val[name]["per_seed"] = per_seed
    paired_val = {}
    for name in arms:
        if name == "A_v1_baseline":
            continue
        diffs = {"logloss": [], "accuracy": [], "macro_f1": []}
        for s in SEEDS:
            a = score(setup, probs["A_v1_baseline"][s], "val")
            b = score(setup, probs[name][s], "val")
            for m in diffs:
                diffs[m].append(round(b[m] - a[m], 4))
        paired_val[name] = {m: {"mean": round(float(np.mean(v)), 4), "per_seed": v} for m, v in diffs.items()}
    results["val"] = val
    results["val_paired_vs_A"] = paired_val

    # Decision on val: lowest mean log loss.
    chosen = min(arms, key=lambda n: val[n]["logloss"])
    results["chosen_on_val"] = chosen

    # Test, reported once, for all arms (mean over seeds) plus paired seed-level comparison of chosen vs A.
    test = {}
    for name in arms:
        per_seed = [score(setup, probs[name][s], "test") for s in SEEDS]
        test[name] = {m: round(float(np.mean([r[m] for r in per_seed])), 4) for m in ("logloss", "accuracy", "macro_f1")}
        test[name]["per_seed"] = per_seed
    results["test"] = test

    y_a, pred_a, w_a = pred_arrays(setup, probs["A_v1_baseline"][0], "test")
    _, pred_c, _ = pred_arrays(setup, probs[chosen][0], "test")
    results["test_paired_seed0_chosen_minus_A"] = {
        "accuracy": paired_ci(accuracy, y_a, pred_c, pred_a, w_a),
        "macro_f1": paired_ci(macro_f1, y_a, pred_c, pred_a, w_a),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "experiment_source_table.json"
    path.write_text(json.dumps(results, indent=2))

    print("\nVAL (mean over seeds 0-2)")
    for name in arms:
        v = val[name]
        print(f"  {name:26s} logloss {v['logloss']:.4f}  acc {v['accuracy']:.3f}  mF1 {v['macro_f1']:.3f}")
    print("VAL paired vs A (mean difference, per-seed list)")
    for name, d in paired_val.items():
        print(f"  {name:26s} logloss {d['logloss']['mean']:+.4f} {d['logloss']['per_seed']}  "
              f"acc {d['accuracy']['mean']:+.4f}  mF1 {d['macro_f1']['mean']:+.4f}")
    print(f"chosen on val: {chosen}")
    print("TEST (mean over seeds 0-2)")
    for name in arms:
        t = test[name]
        print(f"  {name:26s} logloss {t['logloss']:.4f}  acc {t['accuracy']:.3f}  mF1 {t['macro_f1']:.3f}")
    print("TEST paired seed 0, chosen minus A:", json.dumps(results["test_paired_seed0_chosen_minus_A"]))
    print("Wrote", path)


if __name__ == "__main__":
    main()
