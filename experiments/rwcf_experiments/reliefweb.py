"""Minimal ReliefWeb API v2 client for report titles and bodies (read-only, resume-safe).

Credentials come from `.env` (RELIEFWEB_API_APPNAME, RELIEFWEB_API_URL). Reports are fetched
by id, with a second condition that keeps only reports without a file, so a report that got an
attachment after the catalog was built is dropped instead of leaking into the no-file model.

Output is JSONL, one record per requested id. Ids that the API did not return (now with a
file, or removed) get `{"id": ..., "missing": true}` so a re-run does not ask for them again.
"""

from __future__ import annotations

import json
from pathlib import Path

from rw_content_format_classifier.reliefweb import ReliefWebError, post_reports, settings  # noqa: F401

REPORT_FIELDS = [
    "id",
    "title",
    "body",  # markdown
    "format.name",
    "date.created",
    "source.id",
    "source.shortname",
    "language.code",
    "file",
]


def no_file_by_id(ids: list[int]) -> dict:
    """Filter: report id in `ids` AND the report has no file."""
    return {
        "operator": "AND",
        "conditions": [{"field": "id", "value": [int(i) for i in ids]}, {"field": "file", "negate": True}],
    }


def _first(value) -> dict:
    if isinstance(value, list) and value:
        return value[0] if isinstance(value[0], dict) else {}
    return value if isinstance(value, dict) else {}


def parse_item(item: dict) -> dict | None:
    """Flatten one API item. Returns None when it has no id."""
    fields = item.get("fields") or {}
    rid = fields.get("id") or item.get("id")
    if rid is None:
        return None
    source = _first(fields.get("source"))
    return {
        "id": int(rid),
        "title": str(fields.get("title") or ""),
        "body": str(fields.get("body") or ""),
        "format": str(_first(fields.get("format")).get("name") or ""),
        "date": str((fields.get("date") or {}).get("created") or ""),
        "source_id": source.get("id"),
        "source_shortname": str(source.get("shortname") or ""),
        "language": str(_first(fields.get("language")).get("code") or ""),
        "has_file": bool(fields.get("file")),
    }


def fetched_ids(path: Path) -> set[int]:
    """Ids already in the output file, including the ones recorded as missing."""
    if not path.exists():
        return set()
    done = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                done.add(int(json.loads(line)["id"]))
    return done


def fetch_no_file_reports(ids: list[int], out_path: Path, batch_size: int = 200, progress: bool = True) -> dict:
    """Fetch reports by id (no-file only), appending to `out_path`. Safe to interrupt and re-run."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = fetched_ids(out_path)
    todo = [int(i) for i in ids if int(i) not in done]
    stats = {"requested": len(ids), "already_done": len(ids) - len(todo), "fetched": 0, "missing": 0}
    with out_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            page = post_reports(
                {
                    "filter": no_file_by_id(chunk),
                    "fields": {"include": REPORT_FIELDS},
                    "sort": ["id:asc"],
                    "limit": len(chunk),
                }
            )
            found = set()
            for item in page.get("data") or []:
                row = parse_item(item)
                if row is None or row["id"] not in chunk:
                    continue
                found.add(row["id"])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            for rid in chunk:
                if rid not in found:
                    fh.write(json.dumps({"id": rid, "missing": True}) + "\n")
            fh.flush()
            stats["fetched"] += len(found)
            stats["missing"] += len(chunk) - len(found)
            if progress:
                print(f"  {start + len(chunk)}/{len(todo)} fetched={stats['fetched']} missing={stats['missing']}", flush=True)
    return stats
