"""Inference code and bundle checks.

The first tests need no data and no model downloads. The golden test runs the exported
bundle when it exists and the title encoder is cached.
"""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rw_content_format_classifier import infer
from rw_content_format_classifier.config import CLASS_NAMES, INFER_DIR, LETTERBOX_FILL, PAGE_BIN_EDGES
from rw_content_format_classifier.export import head_arrays
from rw_content_format_classifier.model import apply_prior_correction, fit_model, pages_block
from rw_content_format_classifier.side_features import PAGE_BIN_NAMES, SideFeatures

K = len(CLASS_NAMES)
META = {
    "pages": {
        "bin_edges": PAGE_BIN_EDGES,
        "bin_names": PAGE_BIN_NAMES,
        "log_pages_mean": 2.1,
        "log_pages_std": 1.3,
    },
    "image": {"size": 224, "letterbox_fill": list(LETTERBOX_FILL)},
}


def test_pages_features_match_training_pages_block():
    side = SideFeatures()
    side.log_pages_mean_, side.log_pages_std_ = 2.1, 1.3
    pages = [None, 1, 2, 3, 4, 5, 9, 10, 19, 20, 49, 50, 300, 0]
    df = pd.DataFrame({"pagecount_input": [np.nan if p is None else float(p) for p in pages]})
    expected = pages_block(df, side)
    got = np.vstack([infer.pages_features(p, META) for p in pages])
    assert np.allclose(got, expected)
    assert got.shape[1] == len(PAGE_BIN_NAMES) + 2


def test_preprocess_image_pads_with_white_and_normalizes():
    image = Image.new("RGB", (100, 50), (255, 255, 255))
    batch = infer.preprocess_image(image, META)
    assert batch.shape == (1, 3, 224, 224) and batch.dtype == np.float32
    # An all-white image stays white after the letterbox, so every pixel has the same value.
    white = (1.0 - infer.IMAGENET_MEAN) / infer.IMAGENET_STD
    assert np.allclose(batch[0], np.broadcast_to(white, (3, 224, 224)), atol=1e-5)
    # A black image on a white canvas keeps white bars above and below.
    black = infer.preprocess_image(Image.new("RGB", (100, 50), (0, 0, 0)), META)
    assert np.allclose(black[0, :, 0, :], np.broadcast_to(white[:, :, 0], (3, 224)), atol=1e-5)


def test_numpy_head_matches_the_sklearn_model():
    rng = np.random.default_rng(0)
    n_per, title_dim, image_dim = 40, 16, 80
    labels = np.repeat(np.arange(K), n_per)
    n = len(labels)
    work = pd.DataFrame({"label_index": labels, "split": "train"})
    title = rng.normal(size=(n, title_dim)) + labels[:, None] * 0.1
    pages = np.hstack([np.eye(9)[rng.integers(0, 9, n)][:, :8], rng.normal(size=(n, 1))])
    image = rng.normal(size=(n, image_dim)).astype(np.float32) + labels[:, None] * 0.05

    fitted = fit_model(work, image, {"title": title, "pages": pages}, sampling="natural", use_image=True, seed=0)
    prior = rng.dirichlet(np.ones(K))
    expected = fitted.predict_proba(np.hstack([title, pages]), image, prior)

    head = head_arrays(fitted, prior)
    got = infer.head_probabilities(head, title, pages, image)
    assert np.allclose(got, expected, atol=1e-5)
    assert np.allclose(got.sum(axis=1), 1.0)
    # The ratio stored in the bundle is the prior correction used in training.
    assert np.allclose(apply_prior_correction(np.full((1, K), 1 / K), fitted.sample_share, prior),
                       (head["prior_ratio"] / head["prior_ratio"].sum())[None, :])


def test_exported_bundle_reproduces_golden_cases():
    pytest.importorskip("onnxruntime")
    if not (INFER_DIR / "golden.json").exists():
        pytest.skip("bundle not exported")
    try:
        bundle = infer.load_bundle(INFER_DIR)
    except Exception as exc:  # encoder not cached and no network
        pytest.skip(f"cannot load the bundle: {exc}")

    golden = json.loads((INFER_DIR / "golden.json").read_text())
    assert golden["model"]["version"] == bundle.meta["version"]
    for case in golden["cases"]:
        result = infer.classify(bundle, case["title"], infer.decode_image(case["image_base64"]), case["pagecount"])
        assert result["label"] == case["label"]
        for name, expected in case["probabilities"].items():
            assert abs(result["probabilities"][name] - expected) <= golden["tolerance"]
