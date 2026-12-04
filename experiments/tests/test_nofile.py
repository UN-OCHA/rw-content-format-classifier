"""Tests for the no-file model: body text, folds, prior, fetch plan and the fit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rwcf_experiments.body_text import LENGTH_BIN_NAMES, clean_markdown, length_bin, length_block
from rw_content_format_classifier.config import CLASS_NAMES
from rwcf_experiments.nofile import (
    ANALYSIS,
    K,
    NEWS,
    fetch_plan,
    fit_predict,
    fold_masks,
    folds,
    paired_bootstrap,
    point_in_time_prior,
)
from rwcf_experiments.reliefweb import no_file_by_id, parse_item


def test_clean_markdown_keeps_words_and_drops_syntax():
    raw = (
        "**Geneva, 12 December 2025** – See [the report](https://x.org/a) now.\n\n"
        "## Key points\n- first\n- second\n![chart](http://i.example/c.png)"
    )
    assert clean_markdown(raw) == "Geneva, 12 December 2025 – See the report now. Key points first second"
    assert clean_markdown("a<br>b &amp; c") == "a b & c"
    assert clean_markdown(None) == "" and clean_markdown("   ") == ""


def test_length_bins_edges():
    words = np.array([0, 1, 50, 51, 150, 151, 400, 401, 1000, 1001, 2500, 2501])
    assert length_bin(words).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]


def test_length_block_shape_and_log():
    block = length_block(np.array([0, 100, 5000]))
    assert block.shape == (3, len(LENGTH_BIN_NAMES) + 1)
    assert block[:, : len(LENGTH_BIN_NAMES)].sum(axis=1).tolist() == [1, 1, 1]
    assert np.allclose(block[:, -1], np.log1p([0, 100, 5000]))


def test_fold_masks_do_not_overlap_and_respect_dates():
    dates = pd.Series(pd.to_datetime(["2025-06-30", "2025-07-01", "2025-09-30", "2025-10-01"], utc=True))
    train, ev = fold_masks(dates, "2025-07-01", "2025-10-01")
    assert train.tolist() == [True, False, False, False]
    assert ev.tolist() == [False, True, True, False]
    assert not (train & ev).any()
    names = [f[0] for f in folds()]
    assert names == ["F1", "F2", "F3", "F4", "F5"]


def _catalog(rows):
    return pd.DataFrame(rows, columns=["report_id", "format_name", "date_created", "has_file"])


def test_point_in_time_prior_ignores_later_reports_and_files():
    news, analysis = CLASS_NAMES[NEWS], CLASS_NAMES[ANALYSIS]
    rows = [
        (1, news, "2025-01-10T00:00:00+00:00", 0),
        (2, news, "2025-02-10T00:00:00+00:00", 0),
        (3, analysis, "2025-03-10T00:00:00+00:00", 0),
        (4, analysis, "2025-04-10T00:00:00+00:00", 1),  # has a file: not in the population
        (5, analysis, "2024-01-10T00:00:00+00:00", 0),  # older than 12 months
        (6, analysis, "2025-07-10T00:00:00+00:00", 0),  # after the fold start
    ]
    prior = point_in_time_prior(_catalog(rows), "2025-07-01")
    assert prior.sum() == 1.0
    assert np.isclose(prior[NEWS], 2 / 3) and np.isclose(prior[ANALYSIS], 1 / 3)
    changed = point_in_time_prior(_catalog(rows[:-1] + [(6, news, "2025-07-10T00:00:00+00:00", 0)]), "2025-07-01")
    assert np.allclose(prior, changed)


def test_fetch_plan_caps_news_per_year_and_keeps_all_other_formats():
    news, analysis = CLASS_NAMES[NEWS], CLASS_NAMES[ANALYSIS]
    rows = [(i, news, "2016-03-01T00:00:00+00:00", 0) for i in range(10)]
    rows += [(100 + i, news, "2025-03-01T00:00:00+00:00", 0) for i in range(10)]
    rows += [(200 + i, analysis, "2017-05-01T00:00:00+00:00", 0) for i in range(4)]
    rows += [(300, analysis, "2025-08-01T00:00:00+00:00", 0)]  # corpus period: not fetched
    rows += [(301, news, "2018-01-01T00:00:00+00:00", 1)]  # has a file: not in the population
    plan = fetch_plan(_catalog(rows), news_per_year=4, seed=0)
    by_year = plan.groupby(["year", "format_name"]).size().to_dict()
    assert by_year[(2016, news)] == 4
    assert by_year[(2025, news)] == 2  # half-year cap
    assert by_year[(2017, analysis)] == 4
    assert 300 not in set(plan["report_id"]) and 301 not in set(plan["report_id"])


def test_fit_predict_handles_formats_without_training_rows():
    rng = np.random.default_rng(0)
    present = [NEWS, ANALYSIS, 1]
    y = np.repeat(present, 60)
    x = rng.normal(size=(len(y), 5)) + y[:, None]
    prior = np.zeros(K)
    prior[present] = [0.9, 0.06, 0.04]
    proba = fit_predict(x, y, x[:10], seed=0, prior=prior)
    assert proba.shape == (10, K)
    absent = [c for c in range(K) if c not in present]
    assert np.allclose(proba[:, absent], 0.0)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_paired_bootstrap_of_identical_models_is_zero():
    rng = np.random.default_rng(1)
    y = rng.choice([NEWS, ANALYSIS, 1], size=300, p=[0.8, 0.12, 0.08])
    p = rng.dirichlet(np.ones(K), size=300)
    out = paired_bootstrap(y, [p], [p], n_boot=20)
    for metric in out.values():
        assert metric["diff"] == 0.0 and metric["ci95"] == [0.0, 0.0]


def test_api_helpers():
    flt = no_file_by_id([5, 6])
    assert flt["operator"] == "AND"
    assert {"field": "file", "negate": True} in flt["conditions"]
    item = {
        "fields": {
            "id": 7, "title": "T", "body": "B", "format": [{"name": "Analysis"}], "date": {"created": "2026-01-01T00:00:00+00:00"},
            "source": [{"id": 3, "shortname": "ACME"}], "language": [{"code": "en"}],
        }
    }
    row = parse_item(item)
    assert row["id"] == 7 and row["format"] == "Analysis" and row["source_shortname"] == "ACME"
    assert row["has_file"] is False
