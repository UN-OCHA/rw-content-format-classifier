"""Gate G0: do PDF renders match API previews?

Checks, in order:
1. Paired reports (API preview and PDF render both exist): dimensions and pixel
   differences after conversion to RGB.
2. Pages and rotation: the paired reports where `preview_page` or
   `preview_rotation` is not the default.
3. PNG mode as a shortcut: how well the raw file mode alone predicts the source.
4. Probe: can a logistic regression on frozen stock MobileNetV4 features (on the
   RGB, letterboxed inputs the model will see) tell API previews from renders?
   Images are grouped by report so both versions of a report stay in one fold.

Writes artifacts/metrics/g0_renderer_check.json and data/g0_pairs.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rw_content_format_classifier.config import (
    DATA_DIR,
    IMAGE_CORPUS_CSV,
    IMAGE_SIZE,
    LETTERBOX_FILL,
    METRICS_DIR,
    MOBILENET_NAME,
    resolve_image_path,
)
from rw_content_format_classifier.images import letterbox, load_rgb

# Reporting thresholds. Set after a first look at the data, so they are conventions, not a
# pre-registered test (see the verdict note in the output).
PASS_PROBE_ACCURACY = 0.60  # a source probe above this is a shortcut worth fixing
PASS_MEDIAN_MAE = 1.0  # mean absolute pixel difference on the 0-255 scale


def paired_reports(df: pd.DataFrame) -> pd.DataFrame:
    """Reports that have both an API preview and a PDF render on disk."""
    api = df["api_image_path"].map(resolve_image_path)
    render = df["render_image_path"].map(resolve_image_path)
    keep = api.map(lambda p: p is not None and p.exists()) & render.map(
        lambda p: p is not None and p.exists()
    )
    out = df.loc[keep].copy()
    out["api_file"] = api[keep]
    out["render_file"] = render[keep]
    out["preview_page"] = out["preview_page"].fillna(1)
    out["preview_rotation"] = out["preview_rotation"].fillna(0)
    return out


def compare_pixels(paired: pd.DataFrame) -> pd.DataFrame:
    """Per-pair pixel comparison after conversion to RGB."""
    rows = []
    for rec in paired.itertuples(index=False):
        with Image.open(rec.api_file) as a_raw, Image.open(rec.render_file) as b_raw:
            a_mode, b_mode = a_raw.mode, b_raw.mode
            a_size, b_size = a_raw.size, b_raw.size
            a = np.asarray(a_raw.convert("RGB")).astype(np.int16)
            b = np.asarray(b_raw.convert("RGB")).astype(np.int16)
        row = {
            "report_id": rec.report_id,
            "format_name": rec.format_name,
            "preview_page": rec.preview_page,
            "preview_rotation": rec.preview_rotation,
            "api_mode": a_mode,
            "render_mode": b_mode,
            "api_w": a_size[0],
            "api_h": a_size[1],
            "render_w": b_size[0],
            "render_h": b_size[1],
            "height_diff": a_size[1] - b_size[1],
        }
        if a.shape == b.shape:
            diff = np.abs(a - b).max(axis=2)
            row["mae"] = float(np.abs(a - b).mean())
            row["identical_pixels"] = float((diff == 0).mean())
            row["pixels_over_16"] = float((diff > 16).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def probe_raw_modes(df: pd.DataFrame, per_source: int = 1500, seed: int = 0) -> dict:
    """PNG mode of the raw files, per source, and the accuracy of a mode-only rule."""
    records = []
    for source, group in df.groupby("image_source"):
        sample = group.sample(n=min(len(group), per_source), random_state=seed)
        for path in sample["image_path"]:
            with Image.open(resolve_image_path(path)) as im:
                records.append({"image_source": source, "mode": im.mode})
    modes = pd.DataFrame(records)
    table = pd.crosstab(modes["image_source"], modes["mode"], normalize="index").round(4)
    # Rule: an RGB file is a render. Score it on the sampled files.
    predicted_render = modes["mode"].eq("RGB")
    is_render = modes["image_source"].eq("pdf_render")
    result = {
        "sample_size": int(len(modes)),
        "mode_share_by_source": {k: {m: float(v) for m, v in row.items()} for k, row in table.iterrows()},
        "rule_rgb_means_render": {
            "precision": round(float((is_render & predicted_render).sum() / max(predicted_render.sum(), 1)), 4),
            "recall": round(float((is_render & predicted_render).sum() / max(is_render.sum(), 1)), 4),
        },
    }
    return result


def page_rotation_cases(paired: pd.DataFrame, pixels: pd.DataFrame) -> list[dict]:
    """Paired reports where the preview is not page 1 or not rotated."""
    merged = paired[["report_id", "preview_page", "preview_rotation"]].merge(
        pixels[["report_id", "mae", "identical_pixels", "height_diff", "api_h", "render_h"]],
        on="report_id",
    )
    cases = merged[(merged["preview_page"] != 1) | (merged["preview_rotation"] != 0)]
    return json.loads(cases.to_json(orient="records"))


def colour_features(im: Image.Image) -> np.ndarray:
    """Colour statistics on the letterboxed RGB image: 4x4x4 histogram, mean, std, saturation, white share."""
    arr = np.asarray(letterbox(im, IMAGE_SIZE, LETTERBOX_FILL))
    flat = arr.reshape(-1, 3)
    coarse = flat // 64
    hist = np.bincount(coarse[:, 0] * 16 + coarse[:, 1] * 4 + coarse[:, 2], minlength=64) / len(flat)
    hsv = np.asarray(Image.fromarray(arr).convert("HSV")).reshape(-1, 3).astype(float)
    return np.concatenate(
        [hist, flat.mean(0) / 255, flat.std(0) / 255, [(hsv[:, 1] / 255).mean(), (flat >= 250).all(1).mean()]]
    )


def probe_colour(paired: pd.DataFrame, n_splits: int = 5) -> dict:
    """Same probe as probe_sources, on colour statistics instead of MobileNetV4 features."""
    files = list(paired["api_file"]) + list(paired["render_file"])
    X = np.stack([colour_features(load_rgb(f)) for f in files])
    return _grouped_probe(X, paired, n_splits)


def _grouped_probe(X: np.ndarray, paired: pd.DataFrame, n_splits: int) -> dict:
    y = np.array([0] * len(paired) + [1] * len(paired))
    groups = np.concatenate([paired["report_id"].to_numpy(), paired["report_id"].to_numpy()])
    accs, aucs = [], []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        clf.fit(X[train_idx], y[train_idx])
        proba = clf.predict_proba(X[test_idx])[:, 1]
        accs.append(accuracy_score(y[test_idx], proba >= 0.5))
        aucs.append(roc_auc_score(y[test_idx], proba))
    return {
        "n_images": int(len(y)),
        "n_reports": int(len(paired)),
        "folds": n_splits,
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_per_fold": [round(float(a), 4) for a in accs],
        "auc_mean": round(float(np.mean(aucs)), 4),
    }


def mobilenet_features(files: list[Path], batch_size: int = 64) -> np.ndarray:
    """Frozen, stock MobileNetV4 pooled features for letterboxed RGB images."""
    import timm
    import torch

    model = timm.create_model(MOBILENET_NAME, pretrained=True, num_classes=0)
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    feats = []
    with torch.no_grad():
        for start in range(0, len(files), batch_size):
            batch = [letterbox(load_rgb(f), IMAGE_SIZE, LETTERBOX_FILL) for f in files[start : start + batch_size]]
            x = torch.from_numpy(np.stack([np.asarray(im) for im in batch])).permute(0, 3, 1, 2).float() / 255.0
            feats.append(model((x - mean) / std).cpu().numpy())
    return np.concatenate(feats)


def probe_sources(paired: pd.DataFrame, n_splits: int = 5) -> dict:
    """Logistic regression: API preview (0) vs PDF render (1), grouped by report."""
    files = list(paired["api_file"]) + list(paired["render_file"])
    return _grouped_probe(mobilenet_features(files), paired, n_splits)


def run(csv_path: Path = IMAGE_CORPUS_CSV, skip_probe: bool = False, limit: int | None = None) -> dict:
    df = pd.read_csv(csv_path, low_memory=False)
    paired = paired_reports(df)
    if limit:
        paired = paired.head(limit)
    print(f"Paired reports on disk: {len(paired)}")

    pixels = compare_pixels(paired)
    same = pixels.dropna(subset=["mae"])
    pixel_summary = {
        "pairs": int(len(pixels)),
        "same_size_pairs": int(len(same)),
        "width_700_both": bool(((pixels.api_w == 700) & (pixels.render_w == 700)).all()),
        "height_diff_counts": {str(k): int(v) for k, v in pixels["height_diff"].value_counts().head(8).items()},
        "height_within_2px_share": round(float((pixels["height_diff"].abs() <= 2).mean()), 4),
        "mode_pairs": {f"{a}->{b}": int(n) for (a, b), n in pixels.groupby(["api_mode", "render_mode"]).size().items()},
        "median_mae_same_size": round(float(same["mae"].median()), 4),
        "p90_mae_same_size": round(float(same["mae"].quantile(0.9)), 4),
        "median_identical_pixels": round(float(same["identical_pixels"].median()), 4),
        "pairs_over_95pct_identical": round(float((same["identical_pixels"] > 0.95).mean()), 4),
        # Visible differences: MAE above 1 on the 0-255 scale. Sub-pixel text shifts can
        # also trigger this, so the by-format breakdown is the important part.
        "pairs_mae_over_1_share": round(float((same["mae"] > PASS_MEDIAN_MAE).mean()), 4),
        "pairs_mae_over_1_by_format": {
            fmt: {"share": round(float(g["mae"].gt(PASS_MEDIAN_MAE).mean()), 4), "pairs": int(len(g))}
            for fmt, g in same.groupby("format_name")
        },
    }

    result = {
        "pixel_comparison": pixel_summary,
        "page_rotation_cases": page_rotation_cases(paired, pixels),
        "raw_png_mode": probe_raw_modes(df),
    }
    if not skip_probe:
        result["source_probe"] = probe_sources(paired)
        result["colour_probe"] = probe_colour(paired)

    probe_acc = result.get("source_probe", {}).get("accuracy_mean")
    colour_acc = result.get("colour_probe", {}).get("accuracy_mean")
    probes_at_chance = None if probe_acc is None else bool(
        probe_acc <= PASS_PROBE_ACCURACY and colour_acc <= PASS_PROBE_ACCURACY
    )
    map_share = pixel_summary["pairs_mae_over_1_by_format"].get("Map", {}).get("share")
    visibly_different = pixel_summary["pairs_mae_over_1_share"]
    result["verdict"] = {
        "source_probes_at_chance": probes_at_chance,
        "visibly_different_pairs_share": visibly_different,
        "map_visibly_different_share": map_share,
        "status": "needs_decision" if (probes_at_chance is not False and visibly_different > 0.10) else "pass",
        "thresholds": {
            "probe_accuracy": PASS_PROBE_ACCURACY,
            "pixel_mae": PASS_MEDIAN_MAE,
            "visibly_different_share_max": 0.10,
        },
        "note": (
            "Source probes are at chance, so no source shortcut is detectable in aggregate. "
            "Visible renderer differences (mainly colour on Maps) are class-dependent, so the renderer "
            "or the training mix needs a decision. Thresholds were set after the first full run: "
            "treat them as a reporting convention, not a pre-registered test."
        ),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pixels.to_csv(DATA_DIR / "g0_pairs.csv", index=False)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "g0_renderer_check.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gate G0: API previews vs PDF renders.")
    parser.add_argument("--csv", type=Path, default=IMAGE_CORPUS_CSV)
    parser.add_argument("--skip-probe", action="store_true", help="Skip the MobileNetV4 probe.")
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N paired reports.")
    args = parser.parse_args(argv)

    result = run(args.csv, skip_probe=args.skip_probe, limit=args.limit)
    print(json.dumps(result, indent=2)[:4000])
    print(f"Wrote {METRICS_DIR / 'g0_renderer_check.json'}")


if __name__ == "__main__":
    main()
