"""Download the report catalog: one row per ReliefWeb report with a title and a known format.

The catalog gives the prior (format mix of recent reports with a file), the title and metadata
fallback for reports that are not in the classified export, and the pool the image sample is
drawn from. It takes about a thousand API calls and is resumable: the crawl writes
``catalog.csv.partial`` and picks up after the last id it saved.

    rwcf-fetch-catalog            # writes data/catalog.csv
    rwcf-fetch-catalog --refresh  # crawl again even if the file exists
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rw_content_format_classifier.config import CATALOG_CSV, CLASS_NAMES
from rw_content_format_classifier.reliefweb import as_list, iter_reports

CATALOG_COLUMNS = [
    "report_id",
    "title",
    "format_id",
    "format_name",
    "date_created",
    "has_file",
    "file_pagecount",
    "source_id",
    "source_ids",
    "source_shortnames",
]
API_FIELDS = [
    "id",
    "title",
    "format.id",
    "format.name",
    "date.created",
    "file.id",
    "file.pagecount",
    "source.id",
    "source.name",
    "source.shortname",
]
TITLE_EXISTS = {"field": "title"}


def file_fields(fields: dict) -> tuple[int, str]:
    """(has_file, largest page count over the report's files; blank when unknown)."""
    files = as_list(fields.get("file"))
    if not files:
        return 0, ""
    counts = []
    for entry in files:
        try:
            counts.append(int(entry.get("pagecount")))
        except (TypeError, ValueError):
            continue
    return 1, str(max(counts)) if counts else ""


def source_fields(fields: dict) -> tuple[str, str, str]:
    """(first source id, all source ids, all source short names), pipe-joined."""
    ids: list[str] = []
    names: list[str] = []
    for entry in as_list(fields.get("source")):
        raw = entry.get("id")
        if raw is not None and str(raw).strip() != "" and str(raw) not in ids:
            ids.append(str(raw))
        name = str(entry.get("shortname") or entry.get("name") or "").strip()
        if name and name.lower() not in {n.lower() for n in names}:
            names.append(name)
    return (ids[0] if ids else ""), "|".join(ids), "|".join(names)


def parse_report(item: dict) -> dict | None:
    """Flatten an API item into a catalog row; None when the title or format is unusable."""
    fields = item.get("fields") or {}
    report_id = fields.get("id") or item.get("id")
    title = str(fields.get("title") or "").strip()
    formats = as_list(fields.get("format"))
    if report_id is None or not title or not formats:
        return None
    format_name = str(formats[0].get("name") or "").strip()
    if format_name not in CLASS_NAMES:
        return None
    has_file, pagecount = file_fields(fields)
    source_id, source_ids, source_shortnames = source_fields(fields)
    return {
        "report_id": int(report_id),
        "title": title,
        "format_id": formats[0].get("id", ""),
        "format_name": format_name,
        "date_created": str((fields.get("date") or {}).get("created") or ""),
        "has_file": has_file,
        "file_pagecount": pagecount,
        "source_id": source_id,
        "source_ids": source_ids,
        "source_shortnames": source_shortnames,
    }


def fetch_catalog(path: Path = CATALOG_CSV, refresh: bool = False) -> Path:
    if path.exists() and not refresh:
        print(f"{path} already exists (use --refresh to crawl again)")
        return path
    partial = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    if refresh:
        partial.unlink(missing_ok=True)

    last_id = 0
    if partial.exists():
        done = pd.read_csv(partial, usecols=["report_id"])
        last_id = int(done["report_id"].max()) if len(done) else 0
        print(f"Resuming after report {last_id} ({len(done)} rows saved)")
    new_file = not partial.exists()
    with partial.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOG_COLUMNS)
        if new_file:
            writer.writeheader()
        for item in tqdm(iter_reports(TITLE_EXISTS, API_FIELDS, start_after_id=last_id), unit="rep"):
            row = parse_report(item)
            if row is not None:
                writer.writerow(row)
            handle.flush()

    df = pd.read_csv(partial, low_memory=False).drop_duplicates("report_id").sort_values("report_id")
    df.to_csv(path, index=False)
    partial.unlink()
    print(f"Wrote {path}: {len(df)} reports")
    print(df["format_name"].value_counts().to_string())
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the ReliefWeb report catalog.")
    parser.add_argument("--out", type=Path, default=CATALOG_CSV)
    parser.add_argument("--refresh", action="store_true", help="crawl again even if the file exists")
    args = parser.parse_args(argv)
    fetch_catalog(args.out, args.refresh)


if __name__ == "__main__":
    main()
