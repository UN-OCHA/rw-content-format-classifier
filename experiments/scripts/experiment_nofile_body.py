"""No-file model: title vs title + body (one embedding) vs title + body (two embeddings).

Every arm is the v1 recipe (blink embeddings, balanced sample, standardized logistic regression,
prior correction) with the body length as a side feature, like the page count in v1.

Arms (T = title embedding, B = body embedding, TB = one embedding of "title + body",
L = body-length block: 7 bins and log1p words):
  prior only           no fit: the point-in-time prior for every report (reference)
  length only          L
  title                T
  title + length       T, L           (reference for the paired comparisons)
  body + length        B, L           (diagnostic)
  title+body 1 emb + L TB, L
  title+body 2 emb + L T, B, L

Evaluation: five forward-chaining folds (see nofile.py). Each fold trains on every report dated
before the block and is scored on the corpus reports inside it; predictions are pooled. Metrics:
- average precision (AP) of "not News" (score = 1 - P(News)), and AP of Analysis and Situation Report
- corrected log loss
- at the corrected argmax: accuracy, macro-F1 over formats with at least MIN_FOCUS_ROWS evaluation
  reports, recall and precision of "not News"
- the same on the snapshot subset (evaluation reports with a pre-edit title and body)
Differences are paired row-bootstrap intervals (same rows and seeds for both arms).

Body text: first BODY_WORDS words of the cleaned markdown. Titles on evaluation rows are
pre-edit where a snapshot exists, otherwise final (see build_nofile_table.py).

Run: PYTHONPATH=src:experiments python experiments/scripts/experiment_nofile_body.py
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from rwcf_experiments.body_text import first_words, length_block
from rw_content_format_classifier.config import BALANCED_SEEDS, CATALOG_CSV, CLASS_NAMES, METRICS_DIR
from rwcf_experiments.nofile import (
    FOLD_EDGES,
    NEWS,
    NOFILE_DIR,
    TABLE_CSV,
    argmax_metrics,
    focus_classes,
    fold_masks,
    folds,
    fit_predict,
    paired_bootstrap,
    point_in_time_prior,
    score_metrics,
)
from rw_content_format_classifier.text import _load_encoder

BODY_WORDS = 512
ENCODER = "blink"
N_BOOT = 200

ARMS = {
    "length only": ("L",),
    "title": ("T",),
    "title + length": ("T", "L"),
    "body + length": ("B", "L"),
    "title+body (1 emb) + length": ("TB", "L"),
    "title+body (2 emb) + length": ("T", "B", "L"),
}
REFERENCE = "title + length"
COMPARISONS = [
    ("title + length", "title"),
    ("title+body (1 emb) + length", "title + length"),
    ("title+body (2 emb) + length", "title + length"),
    ("title+body (2 emb) + length", "title+body (1 emb) + length"),
]


def embed_cached(texts: list[str], tag: str) -> np.ndarray:
    """Blink embeddings of `texts`, computed once per unique text and cached by content hash."""
    digest = hashlib.sha1("\x00".join(texts).encode("utf-8")).hexdigest()[:10]
    path = NOFILE_DIR / f"emb_{ENCODER}_{tag}_{digest}.npy"
    if path.exists():
        return np.load(path)
    unique = pd.Series(texts).drop_duplicates().tolist()
    vectors = _load_encoder(ENCODER).encode(unique, max_length=512, show_progress_bar=False).astype(np.float32)
    lookup = pd.Series(np.arange(len(unique)), index=unique)
    out = vectors[lookup.loc[texts].to_numpy()]
    np.save(path, out)
    return out


def mean_dicts(items: list[dict]) -> dict:
    """Average numeric leaves of dicts that share a structure."""
    first = items[0]
    if isinstance(first, dict):
        return {k: mean_dicts([i[k] for i in items]) for k in first}
    return round(float(np.nanmean([float(i) for i in items])), 4)


def nan_to_none(value):
    """Replace NaN with None so the JSON file is valid."""
    if isinstance(value, dict):
        return {k: nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [nan_to_none(v) for v in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def load_inputs() -> dict:
    """Table, dates, labels, catalog and the (train, eval) matrix for each arm."""
    table = pd.read_csv(TABLE_CSV, low_memory=False)
    for col in ("title_train", "title_eval", "body"):
        table[col] = table[col].fillna("").astype(str)
    dates = pd.to_datetime(table["date"], utc=True)
    y = table["label_index"].to_numpy(dtype=int)
    catalog = pd.read_csv(CATALOG_CSV, usecols=["report_id", "format_name", "date_created", "has_file"], low_memory=False)

    body = [first_words(b, BODY_WORDS) for b in table["body"]]
    tb_train = [f"{t}\n{b}" for t, b in zip(table["title_train"], body)]
    tb_eval = [f"{t}\n{b}" for t, b in zip(table["title_eval"], body)]
    print("embedding titles and bodies ...", flush=True)
    emb_body = embed_cached(body, "body")
    components = {
        "T": (embed_cached(table["title_train"].tolist(), "title_train"), embed_cached(table["title_eval"].tolist(), "title_eval")),
        "B": (emb_body, emb_body),
        "TB": (embed_cached(tb_train, "tb_train"), embed_cached(tb_eval, "tb_eval")),
        "L": (lambda L: (L, L))(length_block(table["body_words"].to_numpy())),
    }
    matrices = {
        arm: (np.hstack([components[c][0] for c in parts]), np.hstack([components[c][1] for c in parts]))
        for arm, parts in ARMS.items()
    }
    return {"table": table, "dates": dates, "y": y, "catalog": catalog, "matrices": matrices}


def main() -> None:
    data = load_inputs()
    table, dates, y, catalog, matrices = (data[k] for k in ("table", "dates", "y", "catalog", "matrices"))

    in_eval = (dates >= pd.Timestamp(FOLD_EDGES[0], tz="UTC")) & (dates < pd.Timestamp(FOLD_EDGES[-1], tz="UTC"))
    eval_pos = {row: i for i, row in enumerate(np.flatnonzero(in_eval.to_numpy()))}
    y_eval = y[in_eval.to_numpy()]
    fold_of = np.zeros(len(y_eval), dtype=int)
    snapshot = table.loc[in_eval, "has_snapshot"].to_numpy(dtype=bool)

    probs = {arm: [np.zeros((len(y_eval), len(CLASS_NAMES))) for _ in BALANCED_SEEDS] for arm in ARMS}
    probs["prior only"] = [np.zeros((len(y_eval), len(CLASS_NAMES))) for _ in BALANCED_SEEDS]
    fold_info = []
    for f_idx, (name, start, end) in enumerate(folds()):
        train_mask, eval_mask = fold_masks(dates, start, end)
        prior = point_in_time_prior(catalog, start)
        tr, ev = np.flatnonzero(train_mask), np.flatnonzero(eval_mask)
        rows = [eval_pos[i] for i in ev]
        fold_of[rows] = f_idx
        fold_info.append(
            {
                "fold": name, "start": start, "end": end, "train_rows": int(len(tr)), "eval_rows": int(len(ev)),
                "eval_non_news": int((y[ev] != NEWS).sum()),
                "prior_news": round(float(prior[NEWS]), 4),
            }
        )
        print(f"{name} [{start}, {end}): train {len(tr)}, eval {len(ev)} (non-News {fold_info[-1]['eval_non_news']})", flush=True)
        for s_idx in range(len(BALANCED_SEEDS)):
            probs["prior only"][s_idx][rows] = prior
        for arm, (x_train, x_eval) in matrices.items():
            for s_idx, seed in enumerate(BALANCED_SEEDS):
                probs[arm][s_idx][rows] = fit_predict(x_train[tr], y[tr], x_eval[ev], seed, prior)
            print(f"  {arm}", flush=True)

    focus = focus_classes(y_eval)
    results = {}
    for arm, per_seed in probs.items():
        entry = {}
        for label, mask in (("all", np.ones(len(y_eval), dtype=bool)), ("snapshot_only", snapshot)):
            seeds_scores = [score_metrics(y_eval[mask], p[mask]) for p in per_seed]
            seeds_argmax = [argmax_metrics(y_eval[mask], p[mask], focus) for p in per_seed]
            entry[label] = {
                "n": int(mask.sum()),
                "n_non_news": int((y_eval[mask] != NEWS).sum()),
                "scores": mean_dicts(seeds_scores),
                "score_sd_over_seeds": {k: round(float(np.std([s[k] for s in seeds_scores])), 4) for k in seeds_scores[0]},
                "argmax": mean_dicts(seeds_argmax),
            }
        entry["per_fold_ap_non_news"] = {
            fold_info[i]["fold"]: round(
                float(np.nanmean([score_metrics(y_eval[fold_of == i], p[fold_of == i])["ap_non_news"] for p in per_seed])), 4
            )
            for i in range(len(fold_info))
        }
        results[arm] = entry

    comparisons = {}
    for a, b in COMPARISONS:
        print(f"bootstrap: {a}  minus  {b}", flush=True)
        comparisons[f"{a}  minus  {b}"] = paired_bootstrap(y_eval, probs[a], probs[b], n_boot=N_BOOT)

    out = {
        "encoder": ENCODER,
        "body_words": BODY_WORDS,
        "seeds": list(BALANCED_SEEDS),
        "folds": fold_info,
        "eval_rows": int(len(y_eval)),
        "eval_class_counts": {CLASS_NAMES[c]: int((y_eval == c).sum()) for c in range(len(CLASS_NAMES)) if (y_eval == c).any()},
        "focus_formats": [CLASS_NAMES[c] for c in focus],
        "arms": results,
        "paired_differences": comparisons,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "nofile_body_comparison.json"
    path.write_text(json.dumps(nan_to_none(out), indent=2))
    print_summary(out)
    print("Wrote", path)


def print_summary(out: dict) -> None:
    print(f"\nEvaluation reports: {out['eval_rows']}  {out['eval_class_counts']}")
    print(f"Focus formats (>= 10 eval rows): {out['focus_formats']}")
    for label in ("all", "snapshot_only"):
        n = next(iter(out["arms"].values()))[label]
        print(f"\n[{label}] n={n['n']}, non-News={n['n_non_news']}")
        print(f"{'arm':32s} {'AP !News':>9s} {'AP Anlys':>9s} {'AP SitRp':>9s} {'logloss':>8s} {'macroF1':>8s} {'nnR':>6s} {'nnP':>6s} {'acc':>6s}")
        for arm, e in out["arms"].items():
            s, a = e[label]["scores"], e[label]["argmax"]
            print(f"{arm:32s} {s['ap_non_news']:9.3f} {s['ap_analysis']:9.3f} {s['ap_situation_report']:9.3f} {s['logloss']:8.3f} "
                  f"{a['macro_f1_focus']:8.3f} {a['non_news_recall']:6.2f} {a['non_news_precision']:6.2f} {a['accuracy']:6.3f}")
    print("\nPaired differences (A minus B), 95% row-bootstrap CI; positive AP = A better, negative log loss = A better:")
    for name, d in out["paired_differences"].items():
        print(f"  {name}")
        for k, v in d.items():
            print(f"    {k:22s} {v['diff']:+.4f}  [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print("\nAP of 'not News' per fold:")
    folds_ = [f["fold"] for f in out["folds"]]
    print(f"{'arm':32s} " + " ".join(f"{f:>6s}" for f in folds_))
    for arm, e in out["arms"].items():
        print(f"{arm:32s} " + " ".join(f"{e['per_fold_ap_non_news'][f]:6.3f}" for f in folds_))


if __name__ == "__main__":
    main()
