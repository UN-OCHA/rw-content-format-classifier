"""Build the training and evaluation table for the no-file model.

Rows:
- API rows: reports dated before CORPUS_START, from data/nofile/api_reports.jsonl.
- Corpus rows: reports dated from CORPUS_START on, from the editor corpus (final_has_file == 0).
  Where the corpus holds a classification-time snapshot (`classify_title` present, about 40% of
  rows) the pre-edit title and body are used. Otherwise the final ones.

Title columns:
- title_eval:  pre-edit title if there is a snapshot, else the final title (used on evaluation rows)
- title_train: pre-edit title if there is a snapshot, else a corrupted copy of the final title
               (same proxy as v1, seeded per report id so it does not depend on row order)

Body: markdown cleaned to plain text on one line (`body`), plus its word count (`body_words`).

Reads:  data/nofile/api_reports.jsonl, data/catalog.csv,
        data/exports/report-final-classify-corpus-*.jsonl
Writes: data/nofile/table.csv, artifacts/metrics/nofile_table_summary.json

Run: PYTHONPATH=src:experiments python experiments/scripts/build_nofile_table.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from rwcf_experiments.body_text import clean_markdown, word_count
from rw_content_format_classifier.classified_export import find_export
from rw_content_format_classifier.config import CATALOG_CSV, CLASS_NAMES, CORRUPT_SEED, METRICS_DIR
from rwcf_experiments.nofile import API_JSONL, CORPUS_START, TABLE_CSV
from rw_content_format_classifier.text import corrupt_title

def corpus_path():
    return find_export()


def corrupted(title: str, source: str, report_id: int) -> str:
    rng = np.random.default_rng([CORRUPT_SEED, int(report_id)])
    return corrupt_title(title, source, rng)


def api_rows() -> pd.DataFrame:
    rows = [json.loads(line) for line in API_JSONL.open(encoding="utf-8") if line.strip()]
    df = pd.DataFrame([r for r in rows if not r.get("missing")])
    if df["has_file"].any():
        raise RuntimeError("API rows with a file slipped through the no-file filter")
    out = pd.DataFrame(
        {
            "report_id": df["id"].astype(int),
            "date": pd.to_datetime(df["date"], utc=True, errors="coerce"),
            "format_name": df["format"],
            "source_id": df["source_id"],
            "source_shortname": df["source_shortname"],
            "title_final": df["title"],
            "title_pre": "",
            "body_raw": df["body"],
            "origin": "api",
        }
    )
    return out[out["date"] < pd.Timestamp(CORPUS_START, tz="UTC")]


def corpus_rows() -> pd.DataFrame:
    df = pd.read_json(corpus_path(), lines=True, dtype=False)
    df = df[df["final_has_file"].astype(str) == "0"].copy()
    df["report_id"] = df["final_nid"].astype(int)
    catalog = pd.read_csv(CATALOG_CSV, usecols=["report_id", "date_created"], low_memory=False)
    catalog["date"] = pd.to_datetime(catalog["date_created"], utc=True, errors="coerce", format="mixed")
    df = df.merge(catalog[["report_id", "date"]], on="report_id", how="left")
    # Reports newer than the catalog: fall back to the latest revision time.
    fallback = pd.to_numeric(df["final_revision_timestamp"], errors="coerce")
    fallback = pd.to_datetime(fallback, unit="s", utc=True, errors="coerce")
    df["date"] = df["date"].fillna(fallback)
    snapshot = df["classify_title"].fillna("").astype(str).str.strip() != ""
    body_pre = df["classify_body"].fillna("").astype(str)
    out = pd.DataFrame(
        {
            "report_id": df["report_id"],
            "date": df["date"],
            "format_name": df["final_content_format_name"],
            "source_id": pd.to_numeric(df["final_source_id"], errors="coerce"),
            "source_shortname": df["final_source_shortname"].fillna(""),
            "title_final": df["final_title"].fillna(""),
            "title_pre": np.where(snapshot, df["classify_title"].fillna(""), ""),
            "body_raw": np.where(snapshot, body_pre, df["final_body"].fillna("")),
            "origin": "corpus",
        }
    )
    return out[out["date"] >= pd.Timestamp(CORPUS_START, tz="UTC")]


def main() -> None:
    table = pd.concat([api_rows(), corpus_rows()], ignore_index=True)
    table = table[table["format_name"].isin(CLASS_NAMES)]
    table = table[table["date"].notna() & (table["title_final"].astype(str).str.strip() != "")]
    table = table.drop_duplicates("report_id").sort_values("date").reset_index(drop=True)

    table["has_snapshot"] = table["title_pre"].astype(str).str.strip() != ""
    table["label_index"] = table["format_name"].map({n: i for i, n in enumerate(CLASS_NAMES)}).astype(int)
    table["title_eval"] = np.where(table["has_snapshot"], table["title_pre"], table["title_final"])
    table["title_train"] = [
        pre if snap else corrupted(final, src, rid)
        for pre, snap, final, src, rid in zip(
            table["title_pre"], table["has_snapshot"], table["title_final"], table["source_shortname"], table["report_id"]
        )
    ]
    table["body"] = table["body_raw"].map(clean_markdown)
    table["body_words"] = table["body"].map(word_count)
    table = table.drop(columns=["body_raw", "title_pre"])

    TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_CSV, index=False)

    words = table["body_words"]
    summary = {
        "rows": int(len(table)),
        "by_origin": table["origin"].value_counts().to_dict(),
        "date_range": [str(table["date"].min()), str(table["date"].max())],
        "by_format_and_origin": {
            f: table.loc[table["format_name"] == f, "origin"].value_counts().to_dict()
            for f in CLASS_NAMES
            if (table["format_name"] == f).any()
        },
        "snapshot_rows": int(table["has_snapshot"].sum()),
        "empty_body_share": round(float((words == 0).mean()), 4),
        "body_words": {"median": float(words.median()), "p90": float(words.quantile(0.9)), "p99": float(words.quantile(0.99))},
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "nofile_table_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Wrote", TABLE_CSV)


if __name__ == "__main__":
    main()
