import numpy as np
import pandas as pd

from rw_content_format_classifier.config import CLASS_NAMES
from rw_content_format_classifier.prior import prior_from_catalog
from rw_content_format_classifier.model import (
    apply_prior_correction,
    balanced_index,
    eval_weights,
)

K = len(CLASS_NAMES)


def test_balanced_index_caps_each_class_and_keeps_small_ones():
    labels = np.array([0] * 10 + [1] * 3 + [2] * 6)
    idx = balanced_index(labels, per_class=4, seed=0)
    counts = np.bincount(labels[idx], minlength=3)
    assert counts.tolist() == [4, 3, 4]
    assert len(set(idx.tolist())) == len(idx)  # no replacement


def test_prior_correction_moves_probabilities_to_catalog_mix():
    proba = np.full((1, K), 1.0 / K)  # balanced model: uniform
    sample_share = np.full(K, 1.0 / K)
    prior = np.zeros(K)
    prior[0], prior[1] = 0.75, 0.25
    adj = apply_prior_correction(proba, sample_share, prior)
    assert np.isclose(adj.sum(), 1.0)
    assert np.isclose(adj[0, 0], 0.75) and np.isclose(adj[0, 1], 0.25)


def test_prior_correction_is_identity_when_sample_matches_prior():
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(K), size=5)
    share = np.full(K, 1.0 / K)
    adj = apply_prior_correction(proba, share, share)
    assert np.allclose(adj, proba)


def test_eval_weights_bring_set_to_prior():
    y = np.array([0, 0, 0, 1])  # 75% / 25% in the evaluation set
    prior = np.zeros(K)
    prior[0], prior[1] = 0.25, 0.75
    w = eval_weights(y, prior)
    # weighted share of each class equals its prior
    assert np.isclose(w[y == 0].sum() / w.sum(), 0.25)
    assert np.isclose(w[y == 1].sum() / w.sum(), 0.75)


def test_prior_window_and_file_filter():
    catalog = pd.DataFrame(
        {
            "format_name": ["Map", "Map", "Analysis", "Map", "Analysis"],
            "date_created": [
                "2026-03-01T00:00:00+00:00",  # in window, has file
                "2026-03-02T00:00:00+00:00",  # in window, no file -> ignored
                "2026-03-03T00:00:00+00:00",  # in window, has file
                "2026-12-01T00:00:00+00:00",  # after window -> ignored
                "2025-01-01T00:00:00+00:00",  # before window -> ignored
            ],
            "has_file": [1, 0, 1, 1, 1],
        }
    )
    shares = prior_from_catalog(catalog, start="2026-01-01", end="2026-11-01")
    map_i, analysis_i = CLASS_NAMES.index("Map"), CLASS_NAMES.index("Analysis")
    assert np.isclose(shares[map_i], 0.5) and np.isclose(shares[analysis_i], 0.5)
    assert np.isclose(shares.sum(), 1.0)
