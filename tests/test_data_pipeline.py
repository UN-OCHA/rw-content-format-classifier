"""Offline tests of the data-acquisition code: catalog rows, API snapshot rows, sampling order."""

from __future__ import annotations

import pandas as pd

from rw_content_format_classifier import catalog, previews
from rw_content_format_classifier.reliefweb import as_list


def item(**fields) -> dict:
    return {"id": str(fields.get("id", 1)), "fields": fields}


def test_as_list_accepts_dict_list_and_none():
    assert as_list(None) == []
    assert as_list({"a": 1}) == [{"a": 1}]
    assert as_list([{"a": 1}, "x"]) == [{"a": 1}]


def test_catalog_row_with_file_and_two_sources():
    row = catalog.parse_report(item(
        id=5, title=" A map ", format=[{"id": 12, "name": "Map"}], date={"created": "2026-01-02T00:00:00+00:00"},
        file=[{"pagecount": 2}, {"pagecount": 7}, {"pagecount": None}],
        source=[{"id": 3, "shortname": "OCHA"}, {"id": 4, "name": "WFP"}],
    ))
    assert row == {
        "report_id": 5, "title": "A map", "format_id": 12, "format_name": "Map",
        "date_created": "2026-01-02T00:00:00+00:00", "has_file": 1, "file_pagecount": "7",
        "source_id": "3", "source_ids": "3|4", "source_shortnames": "OCHA|WFP",
    }


def test_catalog_row_without_file_has_blank_page_count():
    row = catalog.parse_report(item(id=6, title="News", format=[{"id": 8, "name": "News and Press Release"}]))
    assert row["has_file"] == 0 and row["file_pagecount"] == ""


def test_catalog_skips_unknown_format_and_empty_title():
    assert catalog.parse_report(item(id=7, title="x", format=[{"id": 99, "name": "Poster"}])) is None
    assert catalog.parse_report(item(id=8, title="  ", format=[{"id": 12, "name": "Map"}])) is None


def test_snapshot_row_reads_preview_page_and_rotation():
    row = previews.flatten_item(item(
        id=9, title="T", format=[{"id": 12, "name": "Map"}], date={"created": "2026-02-01", "changed": "2026-02-02"},
        file=[
            {"id": 1, "url": "u0", "pagecount": 3},
            {"id": 2, "url": "u1", "pagecount": 10,
             "preview": {"url-large": "https://x/p.png", "version": "2-3-90"}},
        ],
    ))
    assert row["preview_url"] == "https://x/p.png"
    assert (row["preview_page"], row["preview_rotation"]) == (3, 90)
    assert row["api_file_pagecount"] == 10 and row["n_files"] == 2
    assert row["file_url"] == "u1"  # the file that has the preview


def test_snapshot_row_without_preview():
    row = previews.flatten_item(item(id=10, title="T", file=[{"id": 1, "url": "u", "pagecount": 1}]))
    assert row["preview_url"] == "" and row["preview_page"] is None


def test_stratified_order_is_a_permutation_and_spreads_strata():
    frame = pd.DataFrame({
        "report_id": range(100),
        "source_id": [1] * 90 + [2] * 5 + [3] * 5,
        "date_created": ["2025-01-01"] * 100,
    })
    order = previews.stratified_order(frame, seed=0)
    assert sorted(order) == list(range(100))
    # The first three picks come from three different sources.
    assert {frame.loc[i, "source_id"] for i in order[:3]} == {1, 2, 3}
    assert order == previews.stratified_order(frame, seed=0)  # deterministic


def test_download_skips_existing_file(tmp_path):
    from rw_content_format_classifier.reliefweb import download_file

    dest = tmp_path / "a.png"
    dest.write_bytes(b"x")
    assert download_file("http://invalid.invalid/a.png", dest) == (True, "cached")
