"""Sensitivity check: is the title+body (2 emb) result a regularisation artefact?

In the main comparison every arm uses C = 1.0, which gives the two-embedding arm twice the input
dimensions of the others and a much worse log loss. This reruns three arms over a grid of C on the
same folds, seeds and metrics, then does a forward check: C is picked per arm on the early folds
(F1-F3, by AP of "not News") and that choice is scored on the late folds (F4-F5), so the reported
late-fold numbers do not use their own labels to choose C. C = 1.0 reproduces the main run.

Writes: artifacts/metrics/nofile_regularisation_check.json

Run: PYTHONPATH=src:experiments:experiments/scripts python experiments/scripts/nofile_regularisation_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_nofile_body import load_inputs, nan_to_none  # noqa: E402

from rw_content_format_classifier.config import BALANCED_SEEDS, CLASS_NAMES, METRICS_DIR  # noqa: E402
from rwcf_experiments.nofile import (  # noqa: E402
    FOLD_EDGES,
    NEWS,
    argmax_metrics,
    fit_predict,
    focus_classes,
    fold_masks,
    folds,
    paired_bootstrap,
    point_in_time_prior,
    score_metrics,
)

ARMS = ("title + length", "title+body (1 emb) + length", "title+body (2 emb) + length")
C_VALUES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
EARLY_FOLDS = 3  # F1-F3 choose C, F4-F5 score it


def summarise(y: np.ndarray, per_seed: list[np.ndarray], mask: np.ndarray, focus: list[int]) -> dict:
    scores = [score_metrics(y[mask], p[mask]) for p in per_seed]
    argmax = [argmax_metrics(y[mask], p[mask], focus) for p in per_seed]
    entry = {k: round(float(np.nanmean([s[k] for s in scores])), 4) for k in scores[0]}
    for key in ("macro_f1_focus", "non_news_recall", "non_news_precision"):
        entry[key] = round(float(np.mean([a[key] for a in argmax])), 4)
    entry["n"] = int(mask.sum())
    entry["n_non_news"] = int((y[mask] != NEWS).sum())
    return entry


def main() -> None:
    data = load_inputs()
    table, dates, y, catalog, matrices = (data[k] for k in ("table", "dates", "y", "catalog", "matrices"))
    in_eval = ((dates >= pd.Timestamp(FOLD_EDGES[0], tz="UTC")) & (dates < pd.Timestamp(FOLD_EDGES[-1], tz="UTC"))).to_numpy()
    eval_pos = {row: i for i, row in enumerate(np.flatnonzero(in_eval))}
    y_eval = y[in_eval]
    focus = focus_classes(y_eval)

    plan = []
    fold_of = np.zeros(len(y_eval), dtype=int)
    for f_idx, (name, start, end) in enumerate(folds()):
        train_mask, eval_mask = fold_masks(dates, start, end)
        tr, ev = np.flatnonzero(train_mask), np.flatnonzero(eval_mask)
        rows = [eval_pos[i] for i in ev]
        fold_of[rows] = f_idx
        plan.append((tr, ev, rows, point_in_time_prior(catalog, start)))
    masks = {"all": np.ones(len(y_eval), dtype=bool), "early": fold_of < EARLY_FOLDS, "late": fold_of >= EARLY_FOLDS}

    results: dict[str, dict] = {}
    for arm in ARMS:
        x_train, x_eval = matrices[arm]
        for C in C_VALUES:
            per_seed = [np.zeros((len(y_eval), len(CLASS_NAMES))) for _ in BALANCED_SEEDS]
            for tr, ev, rows, prior in plan:
                for s_idx, seed in enumerate(BALANCED_SEEDS):
                    per_seed[s_idx][rows] = fit_predict(x_train[tr], y[tr], x_eval[ev], seed, prior, C=C)
            entry = {part: summarise(y_eval, per_seed, mask, focus) for part, mask in masks.items()}
            entry["predicted_non_news_share"] = round(float(np.mean([(p.argmax(1) != NEWS).mean() for p in per_seed])), 4)
            results[f"{arm} | C={C:g}"] = entry
            a = entry["all"]
            print(f"{arm:30s} C={C:<6g} AP!News {a['ap_non_news']:.3f}  APAnlys {a['ap_analysis']:.3f}  "
                  f"APSitRp {a['ap_situation_report']:.3f}  logloss {a['logloss']:.3f}  "
                  f"F1 {a['macro_f1_focus']:.3f}  nnR {a['non_news_recall']:.2f}  nnP {a['non_news_precision']:.2f}", flush=True)

    # Forward check: choose C on early folds (AP of "not News"), report the same C on late folds.
    forward = {}
    for arm in ARMS:
        best = max(C_VALUES, key=lambda c: results[f"{arm} | C={c:g}"]["early"]["ap_non_news"])
        chosen, at_one = results[f"{arm} | C={best:g}"], results[f"{arm} | C=1"]
        forward[arm] = {"chosen_C": best, "late_at_chosen_C": chosen["late"], "late_at_C1": at_one["late"]}

    print("\nForward check: C chosen on F1-F3 by AP of not-News, scored on F4-F5")
    print(f"{'arm':30s} {'C':>6s} | {'AP!News':>8s} {'APAnlys':>8s} {'APSitRp':>8s} {'logloss':>8s} | at C=1: {'AP!News':>8s} {'logloss':>8s}")
    for arm, f in forward.items():
        c, o = f["late_at_chosen_C"], f["late_at_C1"]
        print(f"{arm:30s} {f['chosen_C']:6g} | {c['ap_non_news']:8.3f} {c['ap_analysis']:8.3f} {c['ap_situation_report']:8.3f} {c['logloss']:8.3f} |"
              f"         {o['ap_non_news']:8.3f} {o['logloss']:8.3f}")
    print(f"(late folds: n={masks['late'].sum()}, non-News={(y_eval[masks['late']] != NEWS).sum()})")

    # Paired bootstrap of the forward-check models on the late folds (each arm at its chosen C).
    late = np.flatnonzero(masks["late"])
    late_probs = {}
    for arm in ARMS:
        x_train, x_eval = matrices[arm]
        per_seed = [np.zeros((len(y_eval), len(CLASS_NAMES))) for _ in BALANCED_SEEDS]
        for tr, ev, rows, prior in plan[EARLY_FOLDS:]:
            for s_idx, seed in enumerate(BALANCED_SEEDS):
                per_seed[s_idx][rows] = fit_predict(x_train[tr], y[tr], x_eval[ev], seed, prior, C=forward[arm]["chosen_C"])
        late_probs[arm] = [p[late] for p in per_seed]
    pairs = [
        ("title+body (1 emb) + length", "title + length"),
        ("title+body (2 emb) + length", "title + length"),
        ("title+body (2 emb) + length", "title+body (1 emb) + length"),
    ]
    forward_diffs = {}
    print("\nForward check, paired differences on F4-F5 (A minus B, each at its chosen C), 95% row-bootstrap CI:")
    for a, b in pairs:
        diff = paired_bootstrap(y_eval[late], late_probs[a], late_probs[b], n_boot=200)
        forward_diffs[f"{a}  minus  {b}"] = diff
        print(f"  {a}  minus  {b}")
        for k, v in diff.items():
            print(f"    {k:22s} {v['diff']:+.4f}  [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")

    out = {
        "note": "C is compared on the evaluation folds; only the forward check chooses C without using the late folds",
        "seeds": list(BALANCED_SEEDS),
        "eval_rows": int(len(y_eval)),
        "early_folds": [f[0] for f in folds()[:EARLY_FOLDS]],
        "results": results,
        "forward_check": forward,
        "forward_check_paired_differences": forward_diffs,
    }
    path = METRICS_DIR / "nofile_regularisation_check.json"
    path.write_text(json.dumps(nan_to_none(out), indent=2))
    print("Wrote", path)


if __name__ == "__main__":
    main()
