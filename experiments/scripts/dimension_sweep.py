"""Dimension and head sweep for the simple fusion model (v1).

Question: does more image or title dimensionality, or a non-linear head, improve v1?

Protocol (val decides, test is reported once for the chosen configuration):
1. Sweep on val with seed 0: image PCA dimension (64, 128, 256, full 1280) x C (0.1, 1, 10)
   for logistic regression on blink titles; potion titles at C=1; an MLP head at two dims.
2. Pick the best configuration by catalog-weighted val log loss (11 formats, after prior
   correction), the same rule as the late fusion test.
3. Check the chosen configuration and the current v1 setting (blink, PCA 64, C=1) on val
   with seeds 1 and 2, then score both on test for seeds 0, 1 and 2.

Output: artifacts/metrics/dimension_sweep.json

Run: PYTHONPATH=src:experiments python experiments/scripts/dimension_sweep.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rwcf_experiments.evaluate import accuracy, macro_f1, paired_ci  # noqa: E402

from rw_content_format_classifier.config import BALANCED_PER_CLASS, CLASS_NAMES, METRICS_DIR  # noqa: E402
from rw_content_format_classifier.model import (  # noqa: E402
    apply_prior_correction,
    balanced_index,
    eval_weights,
    prepare,
    weighted_metrics,
)

K = len(CLASS_NAMES)
BASELINE = dict(title="blink", image_dim=64, head="logreg", C=1.0)
SWEEP_DIMS = (64, 128, 256, 1280)
SWEEP_C = (0.1, 1.0, 10.0)


def fit_predict(setup: dict, *, title: str, image_dim: int, head: str, C: float, seed: int) -> dict:
    work, prior = setup["work"], setup["prior"]
    y = work["label_index"].astype(int).to_numpy()
    train_pos = np.flatnonzero((work["split"] == "train").to_numpy())
    idx = train_pos[balanced_index(y[train_pos], BALANCED_PER_CLASS, seed)]
    share = np.bincount(y[idx], minlength=K) / len(idx)

    blocks = [setup["titles"][title], setup["blocks"]["pages"], setup["blocks"]["aspect"]]
    if image_dim:
        image = setup["image"]
        if image_dim < image.shape[1]:
            image = PCA(n_components=image_dim, random_state=seed).fit(image[idx]).transform(image)
        blocks.append(image)
    x = np.hstack(blocks)
    scaler = StandardScaler().fit(x[idx])
    xs = scaler.transform(x)

    if head == "logreg":
        clf = LogisticRegression(C=C, max_iter=2000)
    elif head == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1e-4, max_iter=100,
                            early_stopping=True, n_iter_no_change=10, random_state=seed)
    else:
        raise ValueError(head)
    clf.fit(xs[idx], y[idx])
    proba = apply_prior_correction(clf.predict_proba(xs), share, prior)
    return {"proba": proba, "dims": int(x.shape[1])}


def val_score(setup: dict, proba: np.ndarray) -> dict:
    mask = (setup["work"]["split"] == "val").to_numpy()
    y = setup["work"].loc[mask, "label_index"].astype(int).to_numpy()
    p = proba[mask]
    w = eval_weights(y, setup["prior"])
    logloss = float(-(w * np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))).sum() / w.sum())
    m = weighted_metrics(y, p.argmax(1), w)
    return {"val_logloss": round(logloss, 4), "val_weighted_accuracy": m["weighted_accuracy"],
            "val_weighted_macro_f1": m["weighted_macro_f1"]}


def test_arrays(setup: dict, proba: np.ndarray):
    mask = (setup["work"]["split"] == "test").to_numpy()
    y = setup["work"].loc[mask, "label_index"].astype(int).to_numpy()
    return y, proba[mask].argmax(1), eval_weights(y, setup["prior"])


def main() -> None:
    setup = prepare(title_keys=("blink", "potion"))
    t0 = time.time()
    sweep = []

    def run(name: str, cfg: dict, seed: int = 0) -> dict:
        t = time.time()
        out = fit_predict(setup, seed=seed, **cfg)
        row = {"name": name, "config": cfg, "seed": seed, "dims": out["dims"], **val_score(setup, out["proba"])}
        row["seconds"] = round(time.time() - t, 1)
        sweep.append(row)
        print(f"{name:32s} dims {out['dims']:5d}  val logloss {row['val_logloss']:.4f}  "
              f"acc {row['val_weighted_accuracy']:.3f}  mF1 {row['val_weighted_macro_f1']:.3f}  "
              f"({row['seconds']}s)", flush=True)
        return row

    for dim in SWEEP_DIMS:
        for C in SWEEP_C:
            run(f"blink_logreg_img{dim}_C{C:g}", dict(title="blink", image_dim=dim, head="logreg", C=C))
    run("potion_logreg_img64_C1", dict(title="potion", image_dim=64, head="logreg", C=1.0))
    run("potion_logreg_img256_C1", dict(title="potion", image_dim=256, head="logreg", C=1.0))
    run("blink_mlp_img64", dict(title="blink", image_dim=64, head="mlp", C=1.0))
    run("blink_mlp_img256", dict(title="blink", image_dim=256, head="mlp", C=1.0))

    # Choose by val log loss among the sweep (seed 0).
    best = min(sweep, key=lambda r: r["val_logloss"])
    chosen = best["config"]
    print(f"\nchosen on val: {best['name']} (val logloss {best['val_logloss']})")

    # Robustness on val for chosen and baseline: seeds 1 and 2.
    robust = {}
    for label, cfg in (("baseline", BASELINE), ("chosen", chosen)):
        rows = [run(f"{label}_seed{s}", cfg, seed=s) for s in (1, 2)]
        robust[label] = rows

    # Test: chosen vs baseline, seeds 0, 1, 2 (reported once).
    test = {"baseline": [], "chosen": []}
    for seed in (0, 1, 2):
        probs = {}
        for label, cfg in (("baseline", BASELINE), ("chosen", chosen)):
            probs[label] = fit_predict(setup, seed=seed, **cfg)["proba"]
        y, pred_b, w = test_arrays(setup, probs["baseline"])
        _, pred_c, _ = test_arrays(setup, probs["chosen"])
        test["baseline"].append({"seed": seed, "accuracy": round(float(accuracy(y, pred_b, w)), 4),
                                 "macro_f1": round(float(macro_f1(y, pred_b, w)), 4)})
        test["chosen"].append({"seed": seed, "accuracy": round(float(accuracy(y, pred_c, w)), 4),
                               "macro_f1": round(float(macro_f1(y, pred_c, w)), 4)})
        if seed == 0:
            paired = {"accuracy": paired_ci(accuracy, y, pred_c, pred_b, w),
                      "macro_f1": paired_ci(macro_f1, y, pred_c, pred_b, w)}
        print(f"test seed {seed}: baseline acc {test['baseline'][-1]['accuracy']:.3f} "
              f"chosen acc {test['chosen'][-1]['accuracy']:.3f}", flush=True)

    out = {
        "protocol": "sweep and choose on val (seed 0); robustness on val (seeds 1, 2); test reported once",
        "baseline": BASELINE,
        "chosen": chosen,
        "chosen_by": "lowest catalog-weighted val log loss in the sweep",
        "sweep": sweep,
        "val_robustness": robust,
        "test": test,
        "test_paired_chosen_minus_baseline_seed0": paired,
        "seconds_total": round(time.time() - t0, 1),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "dimension_sweep.json"
    path.write_text(json.dumps(out, indent=2))
    print("paired test (seed 0), chosen minus baseline:", json.dumps(paired))
    print("Wrote", path)


if __name__ == "__main__":
    main()
