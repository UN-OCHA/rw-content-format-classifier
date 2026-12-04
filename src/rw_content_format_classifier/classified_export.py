"""Read the classified-report export written by ``drupal/export-report-final-classify-corpus.php``.

Each JSON line describes one report that went through auto-classification:

- ``final_*``: the report as published (editors may have changed the title and format);
- ``classify_*``: what the classifier saw: the title, file flag and page count before editing.

The export is the source of ``classify_*`` fields, which the API does not keep.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from rw_content_format_classifier.config import EXPORTS_DIR

EXPORT_GLOB = "report-final-classify-corpus-*.jsonl"

FINAL_FIELDS = {
    "final_title": "jsonl_final_title",
    "final_content_format_id": "jsonl_final_format_id",
    "final_content_format_name": "jsonl_final_format_name",
    "final_source_id": "jsonl_final_source_id",
    "final_source_shortname": "jsonl_final_source_shortname",
    "final_has_file": "jsonl_final_has_file",
    "final_file_page_count": "jsonl_final_file_pagecount",
    "final_language_name": "jsonl_final_language",
    "final_moderation_status": "moderation_status",
    "final_revision_timestamp": "final_revision_timestamp",
}
CLASSIFY_FIELDS = {
    "classify_title": "classify_title",
    "classify_content_format_id": "classify_format_id",
    "classify_content_format_name": "classify_format_name",
    "classify_source_id": "classify_source_id",
    "classify_has_file": "classify_has_file",
    "classify_file_page_count": "classify_file_pagecount",
    "classify_revision_timestamp": "classify_revision_timestamp",
    "classify_updated_fields": "classify_updated_fields",
}


def find_export(path: Path | None = None) -> Path:
    """The given file, or the newest export under data/exports/."""
    if path is not None:
        if not Path(path).exists():
            raise FileNotFoundError(f"Classified export not found: {path}")
        return Path(path)
    files = sorted(EXPORTS_DIR.glob(EXPORT_GLOB))
    if not files:
        raise FileNotFoundError(
            f"No {EXPORT_GLOB} in {EXPORTS_DIR}. Run drupal/export-report-final-classify-corpus.php "
            "on the ReliefWeb site and copy the JSONL file there (see README)."
        )
    return files[-1]


def classified_ids(path: Path) -> set[int]:
    """Ids of the reports in the export that went through classification."""
    ids: set[int] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if str(record.get("classified")) == "1":
                ids.add(int(record["final_nid"]))
    return ids


def load_export(path: Path, ids: set[int]) -> tuple[pd.DataFrame, set[int]]:
    """``final_*`` and ``classify_*`` fields for ``ids`` (bodies are skipped).

    Returns the table and the set of ids that were classified.
    """
    rows: list[dict[str, Any]] = []
    classified: set[int] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            report_id = int(record["final_nid"])
            if report_id not in ids:
                continue
            row: dict[str, Any] = {"report_id": report_id}
            for src, dst in FINAL_FIELDS.items():
                row[dst] = record.get(src, "")
            row["jsonl_final_file_url"] = record.get("final_file_url", "")
            if str(record.get("classified")) == "1":
                classified.add(report_id)
                for src, dst in CLASSIFY_FIELDS.items():
                    row[dst] = record.get(src, "")
            rows.append(row)
    return pd.DataFrame(rows), classified
