"""The title-image-fusion model: one logistic regression, balanced training, prior correction.

Population: reports with a file and a thumbnail (`has_file_input == 1`; every kept row has
an image on disk). `has_file` is not a feature: it is 1 for every kept row.

Inputs (standardized, concatenated, in this order):
- title: blink embedding of the title the service sees (pre-edit for classified rows,
  corrupted final title for other training rows)
- pages: page-count bins (missing, 1, 2, 3-4, 5-9, 10-19, 20-49, 50+) and standardized log pages
- image: frozen MobileNetV4 features, PCA to IMAGE_PCA_DIM (fit on the training sample)
No aspect ratio (it gained one agreement with the editor on validation, so it was dropped; see
artifacts/metrics/aspect_direction.json) and no source feature.

Training: a balanced sample (at most BALANCED_PER_CLASS rows per format, drawn from the train
split), so the model does not learn the skewed pool mix.

Correction: the balanced model's probabilities are multiplied by (recent catalog share /
training sample share) and renormalised, so they match the catalog mix of reports with a file.

Evaluation: val and test (classified rows, time split). Each row is weighted by
(catalog share of its format) / (its format's share in the evaluation set), so the metrics
describe the catalog mix.

This module holds the recipe and its helpers. `train.py` fits and evaluates the released
model, `export.py` writes the inference bundle, and the ablation table lives in
experiments/scripts/v1_variants.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from rw_content_format_classifier.config import (
    BALANCED_PER_CLASS,
    CLASS_NAMES,
    IMAGE_PCA_DIM,
)
from rw_content_format_classifier.prior import load_catalog, prior_from_catalog
from rw_content_format_classifier.side_features import PAGE_BIN_NAMES, SideFeatures, _page_bin
from rw_content_format_classifier.table import load_table, title_matrices

K = len(CLASS_NAMES)
N_BOOT = 300

MODEL_BLOCKS = ("title", "pages")  # the released recipe; aspect was dropped


def population_mask(table: pd.DataFrame) -> np.ndarray:
    """Train, val and test rows with a file and a thumbnail on disk."""
    in_splits = table["split"].isin(["train", "val", "test"]).to_numpy()
    has_file = (table["has_file_input"] == 1).to_numpy()
    thumb = table["image_file"].map(lambda p: isinstance(p, str) and Path(p).exists()).to_numpy()
    return in_splits & has_file & thumb


def balanced_index(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Positions of at most `per_class` rows for each class, drawn without replacement."""
    rng = np.random.default_rng(seed)
    picked = []
    for c in range(K):
        pos = np.flatnonzero(labels == c)
        take = min(per_class, len(pos))
        picked.append(rng.choice(pos, size=take, replace=False))
    return np.sort(np.concatenate(picked))


def pages_block(df: pd.DataFrame, side: SideFeatures) -> np.ndarray:
    """Page-count bins (missing first) and standardized log pages. No has_file column."""
    pages = df["pagecount_input"].astype(float).to_numpy()
    n = len(df)
    bins = np.zeros((n, len(PAGE_BIN_NAMES) + 1))
    for i, p in enumerate(pages):
        if np.isnan(p):
            bins[i, 0] = 1
        else:
            bins[i, 1 + _page_bin(p)] = 1
    z = np.where(
        np.isnan(pages),
        0.0,
        (np.log1p(np.nan_to_num(pages)) - side.log_pages_mean_) / side.log_pages_std_,
    )
    return np.hstack([bins, z[:, None]])


def weighted_metrics(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> dict:
    labels = list(range(K))  # per-class recall covers all formats
    recall = {}
    for c in labels:
        in_c = y == c
        recall[CLASS_NAMES[c]] = float(w[in_c & (pred == c)].sum() / w[in_c].sum()) if in_c.any() else float("nan")
    return {
        "n": int(len(y)),
        "weighted_accuracy": round(float(accuracy_score(y, pred, sample_weight=w)), 4),
        # Macro over formats that occur in the truth or the predictions (sklearn default labels).
        "weighted_macro_f1": round(float(f1_score(y, pred, average="macro", sample_weight=w, zero_division=0)), 4),
        "unweighted_accuracy": round(float(accuracy_score(y, pred)), 4),
        "weighted_recall": {k: round(v, 3) for k, v in recall.items()},
        "n_per_class": {CLASS_NAMES[c]: int((y == c).sum()) for c in labels},
    }


def bootstrap_weighted(y: np.ndarray, pred: np.ndarray, w: np.ndarray, seed: int = 0) -> dict:
    """95% percentile intervals for weighted accuracy, weighted macro-F1 and per-class recall."""
    rng = np.random.default_rng(seed)
    acc, mf1, rec = [], [], {c: [] for c in CLASS_NAMES}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        yy, pp, ww = y[idx], pred[idx], w[idx]
        acc.append(accuracy_score(yy, pp, sample_weight=ww))
        mf1.append(f1_score(yy, pp, average="macro", sample_weight=ww, zero_division=0))
        for c in range(K):
            in_c = yy == c
            rec[CLASS_NAMES[c]].append(ww[in_c & (pp == c)].sum() / ww[in_c].sum() if in_c.any() else np.nan)
    ci = lambda a: [round(float(x), 3) for x in np.nanpercentile(a, [2.5, 97.5])]  # noqa: E731
    return {
        "weighted_accuracy_95ci": ci(acc),
        "weighted_macro_f1_95ci": ci(mf1),
        "weighted_recall_95ci": {k: ci(v) for k, v in rec.items()},
    }


def apply_prior_correction(proba: np.ndarray, sample_share: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Re-weight class probabilities from the training mix to the catalog prior."""
    ratio = np.divide(prior, sample_share, out=np.zeros_like(prior), where=sample_share > 0)
    adj = proba * ratio
    return adj / adj.sum(axis=1, keepdims=True)


def eval_weights(y: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Row weights that move an evaluation set to the catalog mix."""
    share = np.bincount(y, minlength=K) / len(y)
    return prior[y] / share[y]


@dataclass
class FittedModel:
    """The fitted pieces of one model. `pca` is None when the image is not used."""

    pca: PCA | None
    scaler: StandardScaler
    clf: LogisticRegression
    sample_share: np.ndarray
    train_idx: np.ndarray

    def features(self, tabular: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Standardized model input for rows given their tabular blocks and raw image features."""
        x = tabular
        if self.pca is not None:
            x = np.hstack([x, self.pca.transform(image)])
        return self.scaler.transform(x)

    def predict_proba(self, tabular: np.ndarray, image: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities, corrected to `prior` when one is given."""
        proba = self.clf.predict_proba(self.features(tabular, image))
        if prior is not None:
            proba = apply_prior_correction(proba, self.sample_share, prior)
        return proba


def fit_model(work, image, blocks, *, sampling="balanced", use_image=True, seed=0) -> FittedModel:
    """Fit one model on the train split of `work`."""
    y = work["label_index"].astype(int).to_numpy()
    train_pos = np.flatnonzero((work["split"] == "train").to_numpy())
    if sampling == "balanced":
        train_idx = train_pos[balanced_index(y[train_pos], BALANCED_PER_CLASS, seed)]
    else:
        train_idx = train_pos
    sample_share = np.bincount(y[train_idx], minlength=K) / len(train_idx)

    x = np.hstack(list(blocks.values()))
    pca = None
    if use_image:
        pca = PCA(n_components=IMAGE_PCA_DIM, random_state=seed).fit(image[train_idx])
        x = np.hstack([x, pca.transform(image)])
    scaler = StandardScaler().fit(x[train_idx])
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(x)[train_idx], y[train_idx])
    if not np.array_equal(clf.classes_, np.arange(K)):
        raise RuntimeError("training sample is missing a format")
    return FittedModel(pca=pca, scaler=scaler, clf=clf, sample_share=sample_share, train_idx=train_idx)


def fit_variant(work, image, blocks, *, sampling, use_image, seed, prior, correct):
    """Fit one model on the train split. Returns probabilities for every row of `work`."""
    fitted = fit_model(work, image, blocks, sampling=sampling, use_image=use_image, seed=seed)
    tabular = np.hstack(list(blocks.values()))
    proba = fitted.predict_proba(tabular, image, prior if correct else None)
    return proba, fitted.sample_share, len(fitted.train_idx)


def evaluate_split(work, mask, proba, prior, bootstrap: bool) -> dict:
    y = work.loc[mask, "label_index"].astype(int).to_numpy()
    pred = proba[mask].argmax(axis=1)
    w = eval_weights(y, prior)
    out = weighted_metrics(y, pred, w)
    if bootstrap:
        out["bootstrap"] = bootstrap_weighted(y, pred, w)
    return out


def prepare(title_keys: tuple[str, ...] = ("blink",)) -> dict:
    """Population, feature blocks and catalog prior, shared by training and the experiments.

    `title_keys` selects the title embeddings to load (see table.TITLE_MATRICES). The
    `aspect` block is only built for the experiments that compare against it.
    """
    if "blink" not in title_keys:
        title_keys = ("blink", *title_keys)
    table, image_all = load_table()
    keep = population_mask(table)
    dropped = (
        table.loc[table["split"].isin(["train", "val", "test"]) & (table["has_file_input"] != 1)]
        .groupby("split").size().astype(int).to_dict()
    )
    work = table.loc[keep].reset_index(drop=True)
    image = image_all[keep]
    titles = title_matrices(table, keys=title_keys)
    titles = {k: v[keep] for k, v in titles.items()}

    side = SideFeatures().fit(work)
    blocks = {
        "title": titles["blink"],
        "pages": pages_block(work, side),
        "aspect": side.transform(work, groups=("aspect",)),
    }
    return {
        "keep": keep,
        "work": work,
        "image": image,
        "blocks": blocks,
        "titles": titles,
        "side": side,
        "prior": prior_from_catalog(load_catalog()),
        "dropped": dropped,
        "val_mask": (work["split"] == "val").to_numpy(),
        "test_mask": (work["split"] == "test").to_numpy(),
    }
