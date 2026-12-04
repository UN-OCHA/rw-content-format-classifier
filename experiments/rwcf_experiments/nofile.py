"""Second model: reports without a file or thumbnail (title, body, body length).

Shared pieces for the data build and the title vs title+body comparison:

- Data: reports with no file. Reports dated from CORPUS_START come from the editor corpus
  (`report-final-classify-corpus-*.jsonl`, which covers about all no-file reports from
  2025-07); older ones come from the API (all non-News reports, plus News sampled per year).
- Folds: forward-chaining blocks. A fold trains on every report dated before the block and is
  evaluated on the corpus reports inside it. The last two blocks are the v1 val and test periods.
- Prior: the format mix of catalog no-file reports in the 12 months before the fold starts,
  so no fold sees its own labels. Same correction as v1 (balanced training, then re-weighting).
- Model: the v1 recipe (balanced sample of at most BALANCED_PER_CLASS per format, standardized
  inputs, logistic regression C=1). Formats with no training rows get probability 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler

from rw_content_format_classifier.config import BALANCED_PER_CLASS, CLASS_NAMES, DATA_DIR
from rw_content_format_classifier.model import apply_prior_correction, balanced_index

K = len(CLASS_NAMES)
NEWS = CLASS_NAMES.index("News and Press Release")
ANALYSIS = CLASS_NAMES.index("Analysis")
SITREP = CLASS_NAMES.index("Situation Report")

NOFILE_DIR = DATA_DIR / "nofile"
PLAN_CSV = NOFILE_DIR / "plan.csv"
API_JSONL = NOFILE_DIR / "api_reports.jsonl"
TABLE_CSV = NOFILE_DIR / "table.csv"

# Data window. API rows: [FETCH_START, CORPUS_START). Corpus rows: from CORPUS_START on.
FETCH_START = "2016-01-01"
CORPUS_START = "2025-07-01"
NEWS_PER_YEAR = 700  # News sampled per year in the API window (2025 gets half: it is a half year)
PLAN_SEED = 0

# Forward-chaining fold edges. Fold i is [EDGES[i], EDGES[i+1]).
FOLD_EDGES = ("2025-07-01", "2025-10-01", "2026-01-01", "2026-04-01", "2026-07-01", "2027-01-01")
PRIOR_MONTHS = 12
MIN_FOCUS_ROWS = 10  # formats with at least this many evaluation rows get F1 and recall/precision


def folds() -> list[tuple[str, str, str]]:
    return [(f"F{i + 1}", FOLD_EDGES[i], FOLD_EDGES[i + 1]) for i in range(len(FOLD_EDGES) - 1)]


def fold_masks(dates: pd.Series, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
    """(train, eval) masks: train is every row before `start`; eval is [start, end)."""
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    return (dates < s).to_numpy(), ((dates >= s) & (dates < e)).to_numpy()


def point_in_time_prior(catalog: pd.DataFrame, start: str, months: int = PRIOR_MONTHS) -> np.ndarray:
    """Format shares of catalog reports without a file created in the `months` before `start`."""
    dates = pd.to_datetime(catalog["date_created"], utc=True, errors="coerce", format="mixed")
    end = pd.Timestamp(start, tz="UTC")
    begin = end - pd.DateOffset(months=months)
    keep = (dates >= begin) & (dates < end) & (catalog["has_file"].astype(int) == 0)
    counts = catalog.loc[keep, "format_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_numpy(float)
    if counts.sum() == 0:
        raise ValueError(f"no no-file catalog reports in the {months} months before {start}")
    return counts / counts.sum()


def fetch_plan(catalog: pd.DataFrame, news_per_year: int = NEWS_PER_YEAR, seed: int = PLAN_SEED) -> pd.DataFrame:
    """Ids to fetch from the API: all non-News no-file reports in the window, News sampled per year."""
    dates = pd.to_datetime(catalog["date_created"], utc=True, errors="coerce", format="mixed")
    window = (
        (dates >= pd.Timestamp(FETCH_START, tz="UTC"))
        & (dates < pd.Timestamp(CORPUS_START, tz="UTC"))
        & (catalog["has_file"].astype(int) == 0)
    )
    pool = catalog.loc[window, ["report_id", "format_name"]].copy()
    pool["year"] = dates[window].dt.year.to_numpy()
    rest = pool[pool["format_name"] != CLASS_NAMES[NEWS]]
    news = pool[pool["format_name"] == CLASS_NAMES[NEWS]]
    picks = []
    for year, part in news.groupby("year"):
        n = news_per_year // 2 if year == pd.Timestamp(CORPUS_START).year else news_per_year
        picks.append(part.sample(n=min(n, len(part)), random_state=seed))
    plan = pd.concat([rest, *picks]).sort_values("report_id").reset_index(drop=True)
    return plan


def fit_predict(x_train, y_train, x_eval, seed: int, prior: np.ndarray, C: float = 1.0) -> np.ndarray:
    """v1 recipe: balanced sample, standardize, logistic regression, then correct to `prior`."""
    idx = balanced_index(y_train, BALANCED_PER_CLASS, seed)
    share = np.bincount(y_train[idx], minlength=K) / len(idx)
    scaler = StandardScaler().fit(x_train[idx])
    clf = LogisticRegression(C=C, max_iter=2000).fit(scaler.transform(x_train[idx]), y_train[idx])
    proba = np.zeros((len(x_eval), K))
    proba[:, clf.classes_] = clf.predict_proba(scaler.transform(x_eval))
    return apply_prior_correction(proba, share, prior)


def log_loss(y: np.ndarray, proba: np.ndarray, floor: float = 1e-6) -> float:
    p = np.clip(proba[np.arange(len(y)), y], floor, 1.0)
    return float(-np.log(p).mean())


def _ap(truth: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(truth, score)) if truth.any() else float("nan")


def score_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics used for the bootstrap: log loss and three average precisions."""
    return {
        "logloss": log_loss(y, proba),
        "ap_non_news": _ap(y != NEWS, 1.0 - proba[:, NEWS]),
        "ap_analysis": _ap(y == ANALYSIS, proba[:, ANALYSIS]),
        "ap_situation_report": _ap(y == SITREP, proba[:, SITREP]),
    }


def argmax_metrics(y: np.ndarray, proba: np.ndarray, focus: list[int]) -> dict:
    """Metrics at the corrected argmax: accuracy, macro-F1 over `focus`, per-format recall/precision."""
    pred = proba.argmax(axis=1)
    out = {
        "accuracy": float((pred == y).mean()),
        "macro_f1_focus": float(f1_score(y, pred, labels=focus, average="macro", zero_division=0)),
    }
    non_news_true, non_news_pred = y != NEWS, pred != NEWS
    hit = int((non_news_true & non_news_pred).sum())
    out["non_news_recall"] = hit / max(int(non_news_true.sum()), 1)
    out["non_news_precision"] = hit / max(int(non_news_pred.sum()), 1)
    per_class = {}
    for c in focus:
        tp = int(((pred == c) & (y == c)).sum())
        per_class[CLASS_NAMES[c]] = {
            "recall": tp / max(int((y == c).sum()), 1),
            "precision": tp / max(int((pred == c).sum()), 1),
            "n": int((y == c).sum()),
        }
    out["per_class"] = per_class
    return out


def focus_classes(y: np.ndarray, min_rows: int = MIN_FOCUS_ROWS) -> list[int]:
    counts = np.bincount(y, minlength=K)
    return [c for c in range(K) if counts[c] >= min_rows]


def paired_bootstrap(
    y: np.ndarray,
    probs_a: list[np.ndarray],
    probs_b: list[np.ndarray],
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, dict]:
    """Mean over seeds of (A - B) for each score metric, with a row-bootstrap 95% interval.

    `probs_a` and `probs_b` are lists of probability matrices (one per training seed). Each
    bootstrap draw uses the same rows for A and B and every seed.
    """
    rng = np.random.default_rng(seed)

    def mean_metrics(rows: np.ndarray, probs: list[np.ndarray]) -> dict[str, float]:
        per_seed = [score_metrics(y[rows], p[rows]) for p in probs]
        return {k: float(np.nanmean([m[k] for m in per_seed])) for k in per_seed[0]}

    everything = np.arange(len(y))
    base_a, base_b = mean_metrics(everything, probs_a), mean_metrics(everything, probs_b)
    draws = {k: [] for k in base_a}
    for _ in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        da, db = mean_metrics(rows, probs_a), mean_metrics(rows, probs_b)
        for k in draws:
            draws[k].append(da[k] - db[k])
    out = {}
    for k, values in draws.items():
        lo, hi = np.nanpercentile(values, [2.5, 97.5])
        out[k] = {"diff": round(base_a[k] - base_b[k], 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    return out
