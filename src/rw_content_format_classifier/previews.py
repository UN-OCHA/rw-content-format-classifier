"""Download report preview images from the ReliefWeb API.

The API serves a first-page preview (``file.preview.url-large``) for most reports with a file.
This is the image the live service sees, so it is the training image for every format.

What is downloaded:

1. every report in the classified export, into ``data/images/api_classified/``;
2. a sample of the catalog, per format, into ``data/images/api_catalog/``. The sample is spread
   evenly over source and year, and stops once a format has ``--per-format`` previews;
3. with ``--replace-renders``, the API preview of every report that so far only has a locally
   rendered preview in ``data/images/pdf_render/``.

Metadata of every report looked at (file, preview URL, page count, language...) is kept in
``data/api_fields.jsonl``, which also makes the corpus build repeatable. Everything is resumable:
existing images and snapshot rows are not fetched again.

    rwcf-fetch-previews                          # classified export + 3,000 per format
    rwcf-fetch-previews --per-format 50 --skip-classified   # small trial
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from rw_content_format_classifier.classified_export import classified_ids, find_export
from rw_content_format_classifier.config import (
    API_FIELDS_JSONL,
    CATALOG_CSV,
    CLASS_NAMES,
    IMAGE_SUFFIXES,
    IMAGES_DIR,
    image_path,
)
from rw_content_format_classifier.reliefweb import as_list, download_file, fetch_by_ids

BATCH = 500
API_FIELDS = [
    "id",
    "title",
    "date.created",
    "date.changed",
    "format.id",
    "format.name",
    "source.id",
    "source.shortname",
    "language.name",
    "language.code",
    "file.id",
    "file.url",
    "file.filename",
    "file.mimetype",
    "file.filesize",
    "file.pagecount",
    "file.uuid",
    "file.preview",
]


# --------------------------------------------------------------------------- #
# API snapshot
# --------------------------------------------------------------------------- #
def parse_preview_version(version: str) -> tuple[int | None, int | None]:
    """Preview versions look like ``<file id>-<page>-<rotation>``."""
    parts = str(version or "").split("-", 2)
    if len(parts) != 3:
        return None, None
    try:
        return int(parts[1]), int(parts[2])
    except ValueError:
        return None, None


def flatten_item(item: dict) -> dict[str, Any]:
    """One API report as a flat row."""
    fields = item.get("fields") or {}
    files = as_list(fields.get("file"))
    counts = []
    for f in files:
        try:
            counts.append(int(f.get("pagecount")))
        except (TypeError, ValueError):
            pass
    with_preview = next(
        (f for f in files if (f.get("preview") or {}).get("url-large") or (f.get("preview") or {}).get("url")),
        None,
    )
    first_file = with_preview or (files[0] if files else {})
    preview = (with_preview or {}).get("preview") or {}
    page, rotation = parse_preview_version(preview.get("version", ""))
    sources = as_list(fields.get("source"))
    formats = as_list(fields.get("format"))
    date = fields.get("date") or {}
    language = as_list(fields.get("language"))
    return {
        "report_id": int(fields.get("id") or item["id"]),
        "api_found": True,
        "api_title": fields.get("title") or "",
        "api_format_id": ",".join(str(f.get("id")) for f in formats if f.get("id") is not None),
        "api_format_name": "|".join(str(f.get("name", "")) for f in formats),
        "date_created": date.get("created") or "",
        "date_changed": date.get("changed") or "",
        "source_ids": "|".join(str(s.get("id")) for s in sources if s.get("id") is not None),
        "source_id": str(sources[0].get("id")) if sources and sources[0].get("id") is not None else "",
        "source_shortname": str(sources[0].get("shortname") or "") if sources else "",
        "language": str(language[0].get("name") or "") if language else "",
        "language_code": str(language[0].get("code") or "") if language else "",
        "n_files": len(files),
        "api_file_pagecount": max(counts) if counts else None,
        "file_url": first_file.get("url") or "",
        "file_name": first_file.get("filename") or "",
        "file_mimetype": first_file.get("mimetype") or "",
        "file_size": first_file.get("filesize") or "",
        "preview_url": preview.get("url-large") or preview.get("url") or "",
        "preview_version": preview.get("version") or "",
        "preview_page": page,
        "preview_rotation": rotation,
    }


def load_snapshot(path: Path = API_FIELDS_JSONL) -> dict[int, dict]:
    known: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                known[int(row["report_id"])] = row
    return known


def update_snapshot(
    ids: list[int], known: dict[int, dict], path: Path = API_FIELDS_JSONL, progress: bool = True
) -> None:
    """Fetch the ids missing from ``known`` and append them to the snapshot file."""
    todo = [i for i in ids if i not in known]
    if not todo:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for start in tqdm(range(0, len(todo), BATCH), desc="API metadata", unit="req", disable=not progress):
            chunk = todo[start : start + BATCH]
            seen: set[int] = set()
            for item in fetch_by_ids(chunk, API_FIELDS):
                row = flatten_item(item)
                seen.add(row["report_id"])
                known[row["report_id"]] = row
                handle.write(json.dumps(row) + "\n")
            for report_id in chunk:
                if report_id not in seen:  # removed or hidden: remember it, do not ask again
                    row = {"report_id": report_id, "api_found": False}
                    known[report_id] = row
                    handle.write(json.dumps(row) + "\n")
            handle.flush()
            time.sleep(0.2)


# --------------------------------------------------------------------------- #
# Choosing reports
# --------------------------------------------------------------------------- #
def stratified_order(frame: pd.DataFrame, seed: int = 0) -> list[int]:
    """Report ids in an order where every prefix is spread evenly over source and year.

    Reports are shuffled inside each (source, year) stratum, then taken round-robin across strata.
    """
    rng = random.Random(seed)
    year = frame["date_created"].astype(str).str[:4]
    strata: dict[str, list[int]] = defaultdict(list)
    for report_id, source, y in zip(frame["report_id"], frame["source_id"].fillna(-1), year):
        strata[f"{source}|{y}"].append(int(report_id))
    queues = []
    for key in sorted(strata):
        ids = strata[key]
        rng.shuffle(ids)
        queues.append(ids)
    rng.shuffle(queues)
    order: list[int] = []
    depth = 0
    while True:
        layer = [q[depth] for q in queues if depth < len(q)]
        if not layer:
            return order
        order.extend(layer)
        depth += 1


def existing_images(source: str) -> set[int]:
    folder = IMAGES_DIR / source
    if not folder.exists():
        return set()
    return {
        int(p.stem) for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.stem.isdigit()
    }


def download_all(jobs: list[tuple[int, str, Path]], workers: int) -> dict[int, tuple[bool, str]]:
    results: dict[int, tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_file, url, dest): rid for rid, url, dest in jobs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Previews", unit="img"):
            results[futures[future]] = future.result()
    return results


def download_group(ids: list[int], source: str, known: dict[int, dict], workers: int) -> tuple[int, int]:
    """Download the previews of ``ids`` (already in ``known``) into ``images/<source>/``.

    Returns (downloaded, failed). Reports without a preview URL are skipped.
    """
    jobs = []
    for report_id in ids:
        row = known.get(report_id) or {}
        if row.get("preview_url"):
            suffix = Path(str(row["preview_url"]).split("?", 1)[0]).suffix.lower() or ".png"
            jobs.append((report_id, row["preview_url"], image_path(source, report_id, suffix)))
    results = download_all(jobs, workers)
    failed = [rid for rid, (ok, _) in results.items() if not ok]
    for rid in failed[:5]:
        print(f"  failed {rid}: {results[rid][1]}")
    return len(results) - len(failed), len(failed)


def fetch_group(
    ids: list[int], source: str, known: dict[int, dict], workers: int, snapshot: Path
) -> tuple[int, int]:
    """Look up ``ids``, then download their previews. Returns (downloaded, failed)."""
    update_snapshot(ids, known, snapshot)
    return download_group(ids, source, known, workers)


def sample_catalog(
    catalog: pd.DataFrame,
    per_format: int,
    exclude: set[int],
    have_image: set[int],
    known: dict[int, dict],
    snapshot: Path,
    workers: int,
    seed: int,
) -> None:
    """Per format, download previews until the format has ``per_format`` API previews."""
    for name in CLASS_NAMES:
        part = catalog[(catalog["format_name"] == name) & (catalog["has_file"] == 1)]
        part = part[~part["report_id"].isin(exclude)]
        order = stratified_order(part, seed)
        have = [i for i in order if i in have_image]
        need = per_format - len(have)
        print(f"{name}: {len(part)} candidates, {len(have)} already have an API preview, need {max(need, 0)}")
        position = 0
        queue = [i for i in order if i not in have_image]
        while need > 0 and position < len(queue):
            chunk = queue[position : position + max(20, int(need * 1.15))]
            position += len(chunk)
            update_snapshot(chunk, known, snapshot, progress=False)
            wanted = [i for i in chunk if (known.get(i) or {}).get("preview_url")][:need]
            ok, _ = download_group(wanted, "api_catalog", known, workers)
            need -= ok


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download preview images from the ReliefWeb API.")
    parser.add_argument("--export", type=Path, default=None, help="classified export (default: newest in data/exports)")
    parser.add_argument("--catalog", type=Path, default=CATALOG_CSV)
    parser.add_argument("--snapshot", type=Path, default=API_FIELDS_JSONL)
    parser.add_argument("--per-format", type=int, default=3000, help="API previews wanted per format from the catalog")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-classified", action="store_true", help="do not fetch the classified export")
    parser.add_argument("--skip-catalog", action="store_true", help="do not sample the catalog")
    parser.add_argument("--replace-renders", action="store_true", help="also fetch the API preview of reports that only have a rendered one")
    args = parser.parse_args(argv)

    known = load_snapshot(args.snapshot)
    classified: set[int] = set()
    if not args.skip_classified or not args.skip_catalog or args.replace_renders:
        try:
            classified = classified_ids(find_export(args.export))
        except FileNotFoundError as exc:
            if not args.skip_classified:
                raise
            print(f"note: {exc}")

    if not args.skip_classified:
        ids = sorted(classified)
        print(f"Classified export: {len(ids)} reports")
        ok, failed = fetch_group(ids, "api_classified", known, args.workers, args.snapshot)
        print(f"  previews: {ok} ok, {failed} failed")

    catalog = None
    if not args.skip_catalog or args.replace_renders:
        catalog = pd.read_csv(args.catalog, low_memory=False)

    if not args.skip_catalog:
        have = existing_images("api_catalog") | existing_images("api_classified")
        sample_catalog(catalog, args.per_format, classified, have, known, args.snapshot, args.workers, args.seed)

    if args.replace_renders:
        have = existing_images("api_catalog") | existing_images("api_classified")
        todo = sorted(existing_images("pdf_render") - have)
        print(f"Rendered-only reports: {len(todo)}")
        for source, ids in (
            ("api_classified", [i for i in todo if i in classified]),
            ("api_catalog", [i for i in todo if i not in classified]),
        ):
            if ids:
                ok, failed = fetch_group(ids, source, known, args.workers, args.snapshot)
                print(f"  {source}: {ok} ok, {failed} failed")
    print("Next: rwcf-build-corpus")


if __name__ == "__main__":
    main()
