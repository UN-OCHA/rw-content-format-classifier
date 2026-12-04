"""Export the title-image-fusion model as an inference bundle for ocha_ai_helper.

Fits the released model (same as `train.py`), writes the train/val/test metrics, then writes
artifacts/infer/title-image-fusion/:
  backbone.onnx  MobileNetV4-small without its classifier, (1, 3, 224, 224) -> (1, 1280)
  head.npz       PCA, scaler, logistic regression, prior (numpy arrays)
  meta.json      name, version, class order, preprocessing, page bins, encoder revision, metrics
  golden.json    a few inputs with the probabilities the bundle must reproduce

The export fails when the bundle does not reproduce the scikit-learn model: the head must
match to 1e-4 on cached features, and the full image-to-probabilities path to E2E_TOLERANCE on
a sample of real rows (the ONNX backbone differs from torch by float rounding, about 1e-5).

Run: rwcf-export   (needs the `export` extra: pip install -e ".[export]")
"""

from __future__ import annotations

import base64
import json
import subprocess
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from rw_content_format_classifier import infer
from rw_content_format_classifier.config import (
    BALANCED_PER_CLASS,
    CLASS_NAMES,
    IMAGE_PCA_DIM,
    IMAGE_SIZE,
    INFER_DIR,
    LETTERBOX_FILL,
    MOBILENET_NAME,
    MODEL_NAME,
    MODEL_VERSION,
    PAGE_BIN_EDGES,
    PRIOR_WINDOW_END,
    PRIOR_WINDOW_START,
    REPO_ROOT,
    TITLE_ENCODERS,
    TRAIN_CUTOFF,
)
from rw_content_format_classifier.model import FittedModel, prepare
from rw_content_format_classifier.side_features import PAGE_BIN_NAMES
from rw_content_format_classifier.train import (
    FINAL_SEED,
    METRICS_PATH,
    evaluate_final,
    fit_final,
    tabular,
    write_metrics,
)

# Pinned revision of the title encoder. Its weights are the same blob as the revision the
# training embeddings were built from (de97a396...); embeddings were identical on 3,000 titles.
ENCODER_REVISION = "be9afd08023ccaee679d5a8039c05dc16e3c6d38"
ENCODER_MAX_LENGTH = None  # same call as the helper's dedup endpoint: no truncation

HEAD_TOLERANCE = 1e-4  # the PCA runs in float32 in scikit-learn, so rounding shows at about 1e-5
E2E_TOLERANCE = 1e-4
E2E_ROWS = 300
GOLDEN_TOLERANCE = 1e-3
GOLDEN_FORMATS = [
    "News and Press Release", "Situation Report", "Map", "Infographic", "Analysis", "Appeal",
]
GOLDEN_IMAGE_SIDE = 160


def head_arrays(fitted: FittedModel, prior: np.ndarray) -> dict[str, np.ndarray]:
    """Everything after the backbone, as plain float64 arrays."""
    ratio = np.divide(prior, fitted.sample_share, out=np.zeros_like(prior), where=fitted.sample_share > 0)
    return {
        "pca_mean": fitted.pca.mean_,
        "pca_components": fitted.pca.components_,
        "scaler_mean": fitted.scaler.mean_,
        "scaler_scale": fitted.scaler.scale_,
        "coef": fitted.clf.coef_,
        "intercept": fitted.clf.intercept_,
        "sample_share": fitted.sample_share,
        "prior": prior,
        "prior_ratio": ratio,
    }


def strip_build_paths(graph) -> None:
    """Drop the exporter's stack traces (they hold local file paths); the graph is unchanged."""
    for node in graph.graph.node:
        del node.metadata_props[:]
    for function in graph.functions:
        for node in function.node:
            del node.metadata_props[:]


def export_backbone(path: Path) -> None:
    """MobileNetV4-small features as a single-file ONNX graph with a fixed batch of 1."""
    import onnx
    import timm
    import torch

    model = timm.create_model(MOBILENET_NAME, pretrained=True, num_classes=0).eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(path), input_names=["input"], output_names=["features"],
        opset_version=18, dynamo=True,
    )
    # Keep one file: fold any external weights back in.
    graph = onnx.load(str(path))
    strip_build_paths(graph)
    onnx.save(graph, str(path), save_as_external_data=False)
    for extra in (Path(str(path) + ".data"),):
        extra.unlink(missing_ok=True)


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    return {"git_sha": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


def library_versions() -> dict:
    import importlib.metadata as md

    return {name: md.version(name) for name in ("torch", "timm", "scikit-learn", "model2vec", "numpy", "onnx")}


def build_meta(setup: dict, metrics: dict, parity: dict | None = None) -> dict:
    side = setup["side"]
    summary = {
        f"{split}_{k}": metrics[split][k]
        for split in ("val", "test") for k in ("weighted_accuracy", "weighted_macro_f1")
    }
    return {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "class_names": CLASS_NAMES,
        "concat_order": ["title", "pages", "image_pca"],
        "title_encoder": {
            "id": TITLE_ENCODERS["blink"],
            "revision": ENCODER_REVISION,
            "max_length": ENCODER_MAX_LENGTH,
            "dim": int(setup["blocks"]["title"].shape[1]),
        },
        "pages": {
            "bin_edges": PAGE_BIN_EDGES,
            "bin_names": PAGE_BIN_NAMES,
            "layout": ["missing", *PAGE_BIN_NAMES, "log_pages_z"],
            "log_pages_mean": side.log_pages_mean_,
            "log_pages_std": side.log_pages_std_,
            "note": "pagecount null -> missing; any number goes through the bins (below 2 -> first bin)",
        },
        "image": {
            "backbone": MOBILENET_NAME,
            "file": "backbone.onnx",
            "input_name": "input",
            "output_name": "features",
            "size": IMAGE_SIZE,
            "letterbox_fill": list(LETTERBOX_FILL),
            "resample": "bilinear",
            "normalize": "imagenet",
            "feature_dim": int(setup["image"].shape[1]),
            "pca_dim": IMAGE_PCA_DIM,
        },
        "head": {
            "file": "head.npz",
            "formula": "pca=(f-pca_mean)@pca_components.T; x=(concat[title,pages,pca]-scaler_mean)/scaler_scale; "
                       "p=softmax(x@coef.T+intercept); p*=prior_ratio; p/=sum(p)",
        },
        "training": {
            "split": "train", "sampling": "balanced", "seed": FINAL_SEED,
            "per_class_cap": BALANCED_PER_CLASS, "train_cutoff": TRAIN_CUTOFF,
            "prior_window": [PRIOR_WINDOW_START, PRIOR_WINDOW_END],
            "trained_at": datetime.now(timezone.utc).date().isoformat(),
            **git_state(),
            "libraries": library_versions(),
        },
        "metrics_file": str(METRICS_PATH.relative_to(REPO_ROOT)),
        "metrics_summary": summary,
        "parity": parity,
    }


# --- checks --------------------------------------------------------------------------------


def check_head(setup: dict, fitted: FittedModel, bundle: infer.Bundle) -> float:
    """Numpy head vs scikit-learn on every population row, using the cached torch features."""
    prior = setup["prior"]
    expected = fitted.predict_proba(tabular(setup), setup["image"], prior)
    blocks = setup["blocks"]
    got = infer.head_probabilities(bundle.head, blocks["title"], blocks["pages"], setup["image"])
    diff = float(np.abs(expected - got).max())
    if diff > HEAD_TOLERANCE:
        raise RuntimeError(f"head parity failed: max abs diff {diff:.2e} > {HEAD_TOLERANCE:.0e}")
    return diff


def check_end_to_end(setup: dict, fitted: FittedModel, bundle: infer.Bundle, n: int = E2E_ROWS, seed: int = 0) -> dict:
    """Image file + title + pagecount -> probabilities through the bundle vs the sklearn model."""
    work, prior = setup["work"], setup["prior"]
    eligible = np.flatnonzero(work["split"].isin(["val", "test"]).to_numpy())
    rows = np.random.default_rng(seed).choice(eligible, size=min(n, len(eligible)), replace=False)
    expected = fitted.predict_proba(tabular(setup)[rows], setup["image"][rows], prior)
    got = np.zeros_like(expected)
    for k, i in enumerate(rows):
        row = work.iloc[i]
        pages = row["pagecount_input"]
        title = row["title_input"] if isinstance(row["title_input"], str) else ""
        result = infer.classify(
            bundle, title, Image.open(row["image_file"]), None if np.isnan(pages) else float(pages),
        )
        got[k] = [result["probabilities"][name] for name in CLASS_NAMES]
    diff = float(np.abs(expected - got).max())
    agreement = float((expected.argmax(1) == got.argmax(1)).mean())
    if diff > E2E_TOLERANCE:
        raise RuntimeError(f"end-to-end parity failed: max abs diff {diff:.2e} > {E2E_TOLERANCE:.0e}")
    return {"rows": int(len(rows)), "max_abs_diff": diff, "label_agreement": agreement}


def golden_case(bundle: infer.Bundle, row, pagecount: int | None, note: str | None = None) -> dict:
    """One regression case: real title, downscaled JPEG thumbnail, probabilities from the bundle."""
    image = Image.open(row["image_file"]).convert("RGB")
    image.thumbnail((GOLDEN_IMAGE_SIDE, GOLDEN_IMAGE_SIDE))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    result = infer.classify(bundle, row["title_input"], infer.decode_image(encoded), pagecount)
    case = {
        "title": row["title_input"],
        "pagecount": pagecount,
        "image_base64": encoded,
        "label": result["label"],
        "probabilities": {k: round(v, 6) for k, v in result["probabilities"].items()},
    }
    if note:
        case["note"] = note
    return case


def write_golden(path: Path, setup: dict, bundle: infer.Bundle) -> None:
    """Regression cases for the helper: one val report per format in GOLDEN_FORMATS, plus a missing page count."""
    work = setup["work"]
    val = work[(work["split"] == "val") & work["title_input"].map(lambda t: isinstance(t, str) and len(t) > 15)]
    val = val[~val["title_input"].str.contains("403 Forbidden")]  # a scraping artefact in some titles
    cases = []
    for fmt in GOLDEN_FORMATS:
        row = val[val["format_name"] == fmt].iloc[0]
        pages = row["pagecount_input"]
        cases.append(golden_case(bundle, row, None if np.isnan(pages) else int(pages)))
    cases.append(golden_case(bundle, val.iloc[0], None, note="page count unknown"))
    path.write_text(json.dumps(
        {"model": {"name": MODEL_NAME, "version": MODEL_VERSION}, "tolerance": GOLDEN_TOLERANCE, "cases": cases},
        indent=1,
    ))


def main() -> None:
    setup = prepare()
    print("fitting ...", flush=True)
    fitted = fit_final(setup)
    metrics = evaluate_final(setup, fitted)
    write_metrics(setup, fitted, metrics)

    INFER_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(INFER_DIR / "head.npz", **head_arrays(fitted, setup["prior"]))
    print("exporting the backbone ...", flush=True)
    export_backbone(INFER_DIR / "backbone.onnx")

    meta = build_meta(setup, metrics)
    (INFER_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    bundle = infer.load_bundle(INFER_DIR)

    print("checking parity ...", flush=True)
    parity = {
        "head_max_abs_diff": check_head(setup, fitted, bundle),
        "end_to_end": check_end_to_end(setup, fitted, bundle),
        "head_tolerance": HEAD_TOLERANCE,
        "end_to_end_tolerance": E2E_TOLERANCE,
    }
    meta["parity"] = parity
    (INFER_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    write_golden(INFER_DIR / "golden.json", setup, bundle)

    print(json.dumps(parity, indent=2))
    print("Wrote", INFER_DIR)


if __name__ == "__main__":
    main()
