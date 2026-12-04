"""Fetch titles and bodies of reports without a file from the ReliefWeb API.

Plan (seeded, from the catalog): every non-News no-file report dated FETCH_START to
CORPUS_START, plus News sampled per year (NEWS_PER_YEAR, half for the partial year). Reports
from CORPUS_START on come from the editor corpus, so they are not fetched.

Each request asks for a batch of ids AND "no file", so a report that has gained a file since the
catalog was built is recorded as missing instead of being fetched. The run is resume-safe.

Reads:  data/catalog.csv, .env (RELIEFWEB_API_APPNAME, RELIEFWEB_API_URL)
Writes: data/nofile/plan.csv, data/nofile/api_reports.jsonl

Run: PYTHONPATH=src:experiments python experiments/scripts/fetch_nofile_bodies.py [--plan-only] [--limit N]
"""

from __future__ import annotations

import argparse

import pandas as pd

from rw_content_format_classifier.config import CATALOG_CSV
from rwcf_experiments.nofile import API_JSONL, NOFILE_DIR, PLAN_CSV, fetch_plan
from rwcf_experiments.reliefweb import fetch_no_file_reports, fetched_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan-only", action="store_true", help="write the plan and stop")
    parser.add_argument("--limit", type=int, default=None, help="fetch only the first N planned ids (smoke test)")
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args()

    catalog = pd.read_csv(CATALOG_CSV, usecols=["report_id", "format_name", "date_created", "has_file"], low_memory=False)
    plan = fetch_plan(catalog)
    NOFILE_DIR.mkdir(parents=True, exist_ok=True)
    plan.to_csv(PLAN_CSV, index=False)
    print(f"Plan: {len(plan)} reports -> {PLAN_CSV}")
    print(plan["format_name"].value_counts().to_string())
    print(f"~{-(-len(plan) // args.batch_size)} API calls at batch size {args.batch_size}")
    if args.plan_only:
        return

    ids = plan["report_id"].astype(int).tolist()
    if args.limit:
        ids = ids[: args.limit]
    stats = fetch_no_file_reports(ids, API_JSONL, batch_size=args.batch_size)
    print("Fetch stats:", stats)
    print(f"{len(fetched_ids(API_JSONL))} ids in {API_JSONL}")


if __name__ == "__main__":
    main()
