import math

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import CLASS_NAMES
from rwcf_experiments.source_table import SourceTable

MAP = CLASS_NAMES.index("Map")
ANALYSIS = CLASS_NAMES.index("Analysis")


def _catalog(rows):
    df = pd.DataFrame(rows, columns=["report_id", "format_name", "date_created", "source_id"])
    return df


def _catalog_fixture():
    # Source 1: Map (2020-01-01), Analysis (2021-01-01), Map (2021-01-01, same time as the Analysis)
    # Source 2: Analysis (2020-06-01)
    # Source 3: Map (2026-01-01) - sets the reference time t0 to 2026-01-01
    return _catalog([
        (1, "Map", "2020-01-01T00:00:00+00:00", 1.0),
        (2, "Analysis", "2021-01-01T00:00:00+00:00", 1.0),
        (3, "Map", "2021-01-01T00:00:00+00:00", 1.0),
        (4, "Analysis", "2020-06-01T00:00:00+00:00", 2.0),
        (5, "Map", "2026-01-01T00:00:00+00:00", 3.0),
    ])


def _query(table, source, when):
    return table.features(pd.Series([source]), pd.Series([when])).iloc[0]


def test_same_time_and_later_reports_are_excluded():
    table = SourceTable(_catalog_fixture())
    f = _query(table, 1.0, "2021-01-01T00:00:00+00:00")
    # Query at 2021-01-01. For source 1, only report 1 (Map, 2020-01-01) is strictly earlier.
    # Report 2 (Analysis) and report 3 (Map) share the query time and must not count.
    t_q = pd.Timestamp("2021-01-01", tz="UTC")
    w1 = 0.5 ** ((t_q - pd.Timestamp("2020-01-01", tz="UTC")).days / 365)  # source 1, Map
    w4 = 0.5 ** ((t_q - pd.Timestamp("2020-06-01", tz="UTC")).days / 365)  # global only, Analysis
    p_glob_analysis = w4 / (w1 + w4)  # global mix before t_q: reports 1 and 4 only
    expected_analysis = (10 * p_glob_analysis) / (w1 + 10)  # shrinkage only, no source counts
    assert math.isclose(f["src_p_Analysis"], expected_analysis, rel_tol=1e-9)
    assert f["src_unseen"] == 0.0


def test_only_earlier_reports_of_the_same_source_count():
    table = SourceTable(_catalog_fixture())
    # Before report 2 and 3 exist, source 1 has only report 1.
    early = _query(table, 1.0, "2020-06-01T00:00:00+00:00")
    assert early["src_unseen"] == 0.0
    # After both, the source's Analysis count is positive.
    later = _query(table, 1.0, "2021-06-01T00:00:00+00:00")
    assert later[f"src_p_Analysis"] > early[f"src_p_Analysis"]


def test_unseen_source_falls_back_to_global_mix():
    table = SourceTable(_catalog_fixture())
    f = _query(table, 99.0, "2026-06-01T00:00:00+00:00")
    assert f["src_unseen"] == 1.0
    assert f["src_log_count"] == 0.0
    # Global mix before 2026-06-01 is the five reports; the feature equals it when unseen.
    total = sum(f[f"src_p_{c}"] for c in CLASS_NAMES)
    assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_decay_gives_half_weight_after_one_half_life():
    # Source 7 has one report exactly one half-life (365 days) before the reference time.
    catalog = _catalog([
        (10, "Map", "2025-01-01T00:00:00+00:00", 7.0),
        (11, "Other", "2026-01-01T00:00:00+00:00", 8.0),  # reference time t0
    ])
    table = SourceTable(catalog)
    f = _query(table, 7.0, "2026-01-01T00:00:00+00:00")
    # Query time is t0 = 2026-01-01, and the Map report is 365 days earlier: weight 0.5.
    assert math.isclose(math.expm1(f["src_log_count"]), 0.5, rel_tol=1e-6)


def test_no_decay_counts_equal_weights():
    catalog = _catalog([
        (10, "Map", "2020-01-01T00:00:00+00:00", 7.0),
        (11, "Map", "2025-01-01T00:00:00+00:00", 7.0),
        (12, "Other", "2026-01-01T00:00:00+00:00", 8.0),
    ])
    table = SourceTable(catalog, half_life_days=float("inf"))
    f = _query(table, 7.0, "2026-01-01T00:00:00+00:00")
    assert math.isclose(math.expm1(f["src_log_count"]), 2.0, rel_tol=1e-9)
    assert f[f"src_p_Map"] > f[f"src_p_Other"]
