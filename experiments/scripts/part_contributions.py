"""Do the title, page count, aspect ratio and thumbnail each decide formats?

Same v1 model as the review (balanced sample, seed 0, prior correction). Measured on the
validation split only.

1. Part scores. The score for each format is the sum of four block contributions (title,
   pages, aspect, thumbnail) plus an intercept and the catalog correction. For each
   validation report we record which block contributes most to the gap between the chosen
   format and the runner-up.
2. Leave-one-out. The model is refit without each block. We count how often the chosen
   format changes, and how agreement with the editor changes.
3. Page count versus a map-like thumbnail. Among validation reports whose thumbnail
   contribution alone picks Map, the editor's Map rate and the full model's Map rate are
   broken down by page-count bin.
4. Landscape versus portrait. Editor and model rates of Map, Infographic and News, plus
   the aspect contribution to those three formats.

Output: artifacts/metrics/part_contributions.json

Run: PYTHONPATH=src:experiments python experiments/scripts/part_contributions.py
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rw_content_format_classifier.config import (
    BALANCED_PER_CLASS,
    CLASS_NAMES,
    IMAGE_PCA_DIM,
    METRICS_DIR,
)
from rw_content_format_classifier.side_features import PAGE_BIN_NAMES, _page_bin
from rw_content_format_classifier.model import (
    apply_prior_correction,
    balanced_index,
    prepare,
)

K = len(CLASS_NAMES)
SEED = 0
MAP = CLASS_NAMES.index("Map")
INFO = CLASS_NAMES.index("Infographic")
NEWS = CLASS_NAMES.index("News and Press Release")
FOCUS = (("Map", MAP), ("Infographic", INFO), ("News and Press Release", NEWS))
PAGE_LABELS = ["unknown", "1", "2", "3-4", "5-9", "10-19", "20-49", "50+"]
BLOCKS = ("title", "pages", "aspect")


def fit_model(setup: dict, block_names: tuple[str, ...], use_image: bool) -> dict:
    """Fit v1 on the balanced training sample. Returns scores for every row."""
    work, prior = setup["work"], setup["prior"]
    y = work["label_index"].astype(int).to_numpy()
    train_pos = np.flatnonzero((work["split"] == "train").to_numpy())
    train_idx = train_pos[balanced_index(y[train_pos], BALANCED_PER_CLASS, SEED)]
    share = np.bincount(y[train_idx], minlength=K) / len(train_idx)

    names = list(block_names)
    parts = [setup["blocks"][n] for n in names]
    if use_image:
        pca = PCA(n_components=IMAGE_PCA_DIM, random_state=SEED).fit(setup["image"][train_idx])
        parts.append(pca.transform(setup["image"]))
        names.append("image")
    x = np.hstack(parts)
    widths = [p.shape[1] for p in parts]
    scaler = StandardScaler().fit(x[train_idx])
    xs = scaler.transform(x)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(xs[train_idx], y[train_idx])
    if not np.array_equal(clf.classes_, np.arange(K)):
        raise RuntimeError("training sample is missing a format")
    proba = apply_prior_correction(clf.predict_proba(xs), share, prior)
    return {"names": names, "widths": widths, "xs": xs, "clf": clf, "proba": proba, "share": share}


def block_contributions(fitted: dict, rows: np.ndarray, prior: np.ndarray) -> dict[str, np.ndarray]:
    """Contribution of each block to the score of every format, for the selected rows.

    Scores are the linear predictor plus the catalog correction, so the highest score is
    the format v1 predicts. The four block contributions and the intercept sum to the
    linear predictor.
    """
    coef = fitted["clf"].coef_
    start = 0
    out = {}
    xs = fitted["xs"][rows]
    total = np.tile(fitted["clf"].intercept_, (len(rows), 1))
    for name, width in zip(fitted["names"], fitted["widths"]):
        sl = slice(start, start + width)
        part = xs[:, sl] @ coef[:, sl].T
        out[name] = part
        total += part
        start += width
    gap = np.max(np.abs(fitted["clf"].decision_function(fitted["xs"][rows]) - total))
    if gap > 1e-4:
        raise RuntimeError(f"block contributions do not rebuild the scores (gap {gap})")
    log_ratio = np.log(np.clip(prior / fitted["share"], 1e-12, None))
    out["catalog_correction"] = np.tile(log_ratio, (len(rows), 1))
    out["score"] = total + out["catalog_correction"]
    return out


def page_bin(pages: np.ndarray) -> np.ndarray:
    bins = np.zeros(len(pages), dtype=int)
    for i, p in enumerate(pages):
        bins[i] = 0 if np.isnan(p) else 1 + _page_bin(p)
    return bins


def rates(labels: np.ndarray) -> dict[str, float]:
    return {name: round(float((labels == idx).mean()), 4) for name, idx in FOCUS}


def main() -> None:
    setup = prepare()
    work, prior = setup["work"], setup["prior"]
    val = np.flatnonzero((work["split"] == "val").to_numpy())
    editor = work["label_index"].astype(int).to_numpy()[val]
    print(f"validation reports: {len(val)}", flush=True)

    full = fit_model(setup, BLOCKS, use_image=True)
    parts = block_contributions(full, val, prior)
    pred = parts["score"].argmax(1)
    if not np.array_equal(pred, full["proba"][val].argmax(1)):
        raise RuntimeError("scores and probabilities disagree on the chosen format")
    full_agree = float((pred == editor).mean())

    # Which block opens the largest gap between the chosen format and the runner-up.
    order = np.argsort(parts["score"], axis=1)
    top, second = order[:, -1], order[:, -2]
    rows_idx = np.arange(len(val))
    block_names = ["title", "pages", "aspect", "image"]
    margins = {}
    for name in block_names:
        margins[name] = parts[name][rows_idx, top] - parts[name][rows_idx, second]
    margin_matrix = np.column_stack([margins[n] for n in block_names])
    leader = margin_matrix.argmax(1)
    leader_counts = {n: int((leader == i).sum()) for i, n in enumerate(block_names)}

    # Leave one block out.
    dropped = {}
    variants = {
        "no_title": (("pages", "aspect"), True),
        "no_pages": (("title", "aspect"), True),
        "no_aspect": (("title", "pages"), True),
        "no_image": (("title", "pages", "aspect"), False),
    }
    for name, (blocks, use_image) in variants.items():
        print(f"fitting {name}", flush=True)
        fitted = fit_model(setup, blocks, use_image)
        other = fitted["proba"][val].argmax(1)
        dropped[name] = {
            "changed_format": round(float((other != pred).mean()), 4),
            "n_changed": int((other != pred).sum()),
            "agreement_with_editor": round(float((other == editor).mean()), 4),
        }

    # Thumbnail contribution alone says Map, by page-count bin.
    image_says_map = parts["image"].argmax(1) == MAP
    bins = page_bin(work["pagecount_input"].astype(float).to_numpy()[val])
    by_pages = []
    for b, label in enumerate(PAGE_LABELS):
        m = image_says_map & (bins == b)
        if not m.any():
            continue
        by_pages.append({
            "pages": label,
            "n": int(m.sum()),
            "model_says_map": round(float((pred[m] == MAP).mean()), 4),
            "editor_says_map": round(float((editor[m] == MAP).mean()), 4),
        })

    # Landscape (width > height) versus portrait.
    aspect = work["image_aspect"].astype(float).to_numpy()[val]
    orientation = {}
    for name, mask in (("landscape", aspect > 1), ("portrait", aspect < 1)):
        if not mask.any():
            continue
        orientation[name] = {
            "n": int(mask.sum()),
            "editor": rates(editor[mask]),
            "model": rates(pred[mask]),
            "mean_aspect_contribution": {
                fmt: round(float(parts["aspect"][mask, idx].mean()), 3) for fmt, idx in FOCUS
            },
        }

    results = {
        "split": "val",
        "n": int(len(val)),
        "seed": SEED,
        "full_agreement_with_editor": round(full_agree, 4),
        "largest_margin_contributor": {k: {"n": v, "share": round(v / len(val), 4)} for k, v in leader_counts.items()},
        "leave_one_out": dropped,
        "image_says_map_by_pages": by_pages,
        "n_image_says_map": int(image_says_map.sum()),
        "orientation": orientation,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "part_contributions.json"
    path.write_text(json.dumps(results, indent=2))

    print(f"\nfull model agrees with the editor on {full_agree:.1%} of {len(val)} validation reports")
    print("largest contributor to the gap between the chosen format and the runner-up:")
    for name in block_names:
        c = leader_counts[name]
        print(f"  {name:8s} {c:5d}  {c / len(val):.1%}")
    print("leave one part out (validation):")
    for name, row in dropped.items():
        print(f"  {name:10s} format changes {row['changed_format']:.1%} ({row['n_changed']})"
              f"   agreement with editor {row['agreement_with_editor']:.1%}")
    print(f"thumbnail contribution alone says Map: {int(image_says_map.sum())} reports")
    print(f"  {'pages':8s} {'n':>5s}  model Map  editor Map")
    for row in by_pages:
        print(f"  {row['pages']:8s} {row['n']:5d}  {row['model_says_map']:8.1%}  {row['editor_says_map']:9.1%}")
    for name, row in orientation.items():
        print(f"{name} n={row['n']}")
        print(f"  editor  Map {row['editor']['Map']:.1%}  Infographic {row['editor']['Infographic']:.1%}"
              f"  News {row['editor']['News and Press Release']:.1%}")
        print(f"  model   Map {row['model']['Map']:.1%}  Infographic {row['model']['Infographic']:.1%}"
              f"  News {row['model']['News and Press Release']:.1%}")
        contrib = row["mean_aspect_contribution"]
        print(f"  aspect contribution  Map {contrib['Map']:+.2f}  Infographic {contrib['Infographic']:+.2f}"
              f"  News {contrib['News and Press Release']:+.2f}")
    print("Wrote", path)


if __name__ == "__main__":
    main()
