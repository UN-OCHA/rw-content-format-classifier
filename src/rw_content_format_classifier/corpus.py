"""Build ``data/image-corpus.csv``: one row per report that has a preview image.

Inputs (all under ``data/``):

- ``images/<source>/<id>.png``: the preview images (``rwcf-fetch-previews``);
- ``api_fields.jsonl``: API metadata snapshot (``rwcf-fetch-previews``);
- ``exports/report-final-classify-corpus-*.jsonl``: classified reports (Drupal export);
- ``catalog.csv``: fallback title and metadata (``rwcf-fetch-catalog``).

Metadata comes from the API snapshot, overridden by the export's ``final_*`` fields for classified
reports, whose ``classify_*`` fields (title, file flag and page count before editing) are added.
When a report has both an API preview and a locally rendered one, the API preview is used.
Image paths are stored relative to ``data/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from tqdm import tqdm

from rw_content_format_classifier.classified_export import find_export, load_export
from rw_content_format_classifier.config import (
    API_FIELDS_JSONL,
    CATALOG_CSV,
    DATA_DIR,
    IMAGE_CORPUS_CSV,
    IMAGE_SUFFIXES,
    IMAGES_DIR,
)
from rw_content_format_classifier.previews import load_snapshot, update_snapshot

FORMAT_ID_MAP = 12
FORMAT_ID_INFOGRAPHIC = 38


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def scan_images(source: str) -> dict[int, Path]:
    """Non-empty images in ``data/images/<source>/``, by report id."""
    folder = IMAGES_DIR / source
    found: dict[int, Path] = {}
    if folder.exists():
        for path in folder.iterdir():
            if path.suffix.lower() in IMAGE_SUFFIXES and path.stem.isdigit() and path.stat().st_size > 0:
                found[int(path.stem)] = path
    return found


def image_info(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as img:
            width, height = img.size
            fmt = img.format or ""
        return {
            "image_ok": True,
            "image_width": width,
            "image_height": height,
            "image_aspect": round(width / height, 4) if height else None,
            "image_format": fmt,
            "image_bytes": path.stat().st_size,
        }
    except Exception:  # noqa: BLE001 - flag unreadable files
        return {
            "image_ok": False,
            "image_width": None,
            "image_height": None,
            "image_aspect": None,
            "image_format": "",
            "image_bytes": path.stat().st_size if path.exists() else None,
        }


def relative(path: Path | None) -> str:
    return str(path.relative_to(DATA_DIR)) if path else ""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def label3(format_id: Any) -> str:
    """Map / Infographic / Other, for a format id."""
    try:
        fid = int(format_id)
    except (TypeError, ValueError):
        return ""
    return "Map" if fid == FORMAT_ID_MAP else "Infographic" if fid == FORMAT_ID_INFOGRAPHIC else "Other"


def _first(*values: Any) -> Any:
    for v in values:
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v) != "":
            return v
    return ""


def _s(v: Any) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _to_int(v: Any) -> int | None:
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v) == "":
            return None
        return int(float(v))
    except (TypeError, ValueError):
        return None


def load_catalog_fallback(path: Path, ids: set[int]) -> pd.DataFrame:
    cols = ["report_id", "title", "format_id", "format_name", "date_created",
            "has_file", "file_pagecount", "source_id", "source_ids", "source_shortnames"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df = df[df["report_id"].isin(ids)].copy()
    return df.rename(columns={
        "title": "cat_title", "format_id": "cat_format_id", "format_name": "cat_format_name",
        "date_created": "cat_date_created", "has_file": "cat_has_file",
        "file_pagecount": "cat_file_pagecount", "source_id": "cat_source_id",
        "source_ids": "cat_source_ids", "source_shortnames": "cat_source_shortname",
    })


# --------------------------------------------------------------------------- #
def build(export: Path | None, catalog: Path, snapshot: Path, fetch_missing: bool) -> pd.DataFrame:
    classified_imgs = scan_images("api_classified")
    catalog_imgs = scan_images("api_catalog")
    rendered_imgs = scan_images("pdf_render")
    print(f"Images: api_classified={len(classified_imgs)} api_catalog={len(catalog_imgs)} "
          f"pdf_render={len(rendered_imgs)}")
    ids = sorted(set(classified_imgs) | set(catalog_imgs) | set(rendered_imgs))
    if not ids:
        raise SystemExit(f"No images under {IMAGES_DIR}. Run rwcf-fetch-previews first.")
    id_set = set(ids)

    known = load_snapshot(snapshot)
    missing = [i for i in ids if i not in known]
    if missing and fetch_missing:
        print(f"{len(missing)} reports are not in the API snapshot; fetching them")
        update_snapshot(missing, known, snapshot)
    elif missing:
        print(f"{len(missing)} reports are not in the API snapshot (use --fetch-missing to add them)")
    api = pd.DataFrame([known[i] for i in ids if i in known])

    export_path = find_export(export)
    jsonl, classified_ids = load_export(export_path, id_set)
    cat = load_catalog_fallback(catalog, id_set)

    df = (
        pd.DataFrame({"report_id": ids})
        .merge(api, on="report_id", how="left")
        .merge(jsonl, on="report_id", how="left")
        .merge(cat, on="report_id", how="left")
    )

    rows: list[dict[str, Any]] = []
    for r in tqdm(df.to_dict(orient="records"), desc="Assemble", unit="rep"):
        rid = int(r["report_id"])
        in_export = isinstance(r.get("jsonl_final_title"), str)
        api_ok = r.get("api_found") == True  # noqa: E712 - NaN-safe (NaN == True is False)

        # Image: API preview first, rendered PDF otherwise.
        api_path = classified_imgs.get(rid) or catalog_imgs.get(rid)
        render_path = rendered_imgs.get(rid)
        if api_path is not None:
            image_source = "api_classified" if rid in classified_imgs else "api_catalog"
            chosen = api_path
        else:
            image_source, chosen = "pdf_render", render_path

        title = _first(r.get("jsonl_final_title"), r.get("api_title"), r.get("cat_title"))
        api_format_id = _s(r.get("api_format_id")).split(",")[0]
        format_id = _first(r.get("jsonl_final_format_id"), api_format_id, r.get("cat_format_id"))
        format_name = _first(
            r.get("jsonl_final_format_name"),
            _s(r.get("api_format_name")).split("|")[0],
            r.get("cat_format_name"),
        )
        classify_title = r.get("classify_title") if isinstance(r.get("classify_title"), str) else ""
        is_classified = rid in classified_ids
        file_pagecount = _first(
            r.get("api_file_pagecount"), r.get("jsonl_final_file_pagecount"), r.get("cat_file_pagecount")
        )
        api_format_label = label3(api_format_id) if api_ok else ""
        date_created = _first(r.get("date_created"), r.get("cat_date_created"))

        row = {
            "report_id": rid,
            "report_url": f"https://reliefweb.int/node/{rid}",
            "title": title,
            "title_source": "export_final" if in_export else ("api" if api_ok else "catalog"),
            "classify_title": classify_title,
            "title_changed": (classify_title.strip() != str(title).strip()) if is_classified and classify_title else None,
            "format_id": _to_int(format_id),
            "format_name": format_name,
            "label3": label3(format_id),
            "classify_format_id": _to_int(r.get("classify_format_id")) if is_classified else None,
            "classify_format_name": r.get("classify_format_name") if is_classified else "",
            "api_format_name": r.get("api_format_name") if api_ok else "",
            "format_drift": (api_format_label != label3(format_id)) if api_ok else None,
            "date_created": date_created,
            "date_changed": r.get("date_changed") if api_ok else "",
            "year": str(date_created)[:4],
            "language": _first(r.get("language"), r.get("jsonl_final_language")),
            "source_id": _first(r.get("jsonl_final_source_id"), r.get("source_id"), r.get("cat_source_id")),
            "source_shortname": _first(
                r.get("jsonl_final_source_shortname"), r.get("source_shortname"), r.get("cat_source_shortname")
            ),
            "source_ids": _first(r.get("source_ids"), r.get("cat_source_ids")),
            "has_file": _to_int(_first(
                r.get("jsonl_final_has_file"),
                1 if (api_ok and r.get("n_files")) else (0 if api_ok else ""),
                r.get("cat_has_file"),
            )),
            "file_pagecount": _to_int(file_pagecount),
            "n_files": _to_int(r.get("n_files")) if api_ok else None,
            "classify_has_file": _to_int(r.get("classify_has_file")) if is_classified else None,
            "classify_file_pagecount": _to_int(r.get("classify_file_pagecount")) if is_classified else None,
            "file_url": _first(r.get("file_url"), r.get("jsonl_final_file_url")),
            "file_name": r.get("file_name") if api_ok else "",
            "file_mimetype": r.get("file_mimetype") if api_ok else "",
            "file_size": r.get("file_size") if api_ok else "",
            "preview_url": r.get("preview_url") if api_ok else "",
            "preview_version": r.get("preview_version") if api_ok else "",
            "preview_page": _to_int(r.get("preview_page")) if api_ok else None,
            "preview_rotation": _to_int(r.get("preview_rotation")) if api_ok else None,
            "image_source": image_source,
            "image_path": relative(chosen),
            "api_image_path": relative(api_path),
            "render_image_path": relative(render_path),
            "in_classified_corpus": is_classified,
            "moderation_status": r.get("moderation_status") if in_export else "",
            "classify_updated_fields": r.get("classify_updated_fields") if is_classified else "",
            "api_found": api_ok,
        }
        row.update(image_info(chosen) if chosen else {"image_ok": False})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> None:
    print(f"\nRows: {len(df)}  (image_ok: {int(df['image_ok'].sum())})")
    print("\nBy image_source:\n", df["image_source"].value_counts().to_string())
    print("\nBy format (image_ok only):\n", df[df["image_ok"]]["format_name"].value_counts().to_string())
    both = int(((df["api_image_path"] != "") & (df["render_image_path"] != "")).sum())
    print(f"\nclassified rows: {int(df['in_classified_corpus'].sum())}; with both an API and a rendered image: {both}")
    print(f"not found in API: {int((~df['api_found']).sum())}; format drift: {int(df['format_drift'].fillna(False).sum())}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the image corpus table.")
    parser.add_argument("--export", type=Path, default=None, help="classified export (default: newest in data/exports)")
    parser.add_argument("--catalog", type=Path, default=CATALOG_CSV)
    parser.add_argument("--snapshot", type=Path, default=API_FIELDS_JSONL)
    parser.add_argument("--out", type=Path, default=IMAGE_CORPUS_CSV)
    parser.add_argument("--fetch-missing", action="store_true",
                        help="ask the API for reports that are not in the snapshot yet")
    args = parser.parse_args(argv)
    df = build(args.export, args.catalog, args.snapshot, args.fetch_missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summarize(df)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
