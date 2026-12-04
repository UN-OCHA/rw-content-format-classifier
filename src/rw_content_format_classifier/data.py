"""Load the image corpus, assign time-based splits and write the training table.

Checks that every image exists, assigns the splits, and chooses the production-like title and
side features for each row. The corpus comes from ``rwcf-build-corpus``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import (
    CLASS_NAMES,
    CLASSIFIED_SAMPLE_WEIGHT,
    DATA_DIR,
    DEFAULT_SAMPLE_WEIGHT,
    IMAGE_CORPUS_CSV,
    METRICS_DIR,
    TEST_START,
    TRAIN_CUTOFF,
    resolve_image_path,
)

SPLITS = ("train", "val", "test", "excluded")


def _as_bool(series: pd.Series) -> pd.Series:
    """Parse flags written as 1/0, True/False or blank."""
    return series.map(lambda v: str(v).strip().lower() in {"1", "1.0", "true"}).astype(bool)


def load_corpus(csv_path: Path = IMAGE_CORPUS_CSV) -> pd.DataFrame:
    """Read the image corpus and add the derived columns the model needs."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Image corpus not found at {csv_path}. Build it with `rwcf-build-corpus` "
            "(see the README, section Data)."
        )
    df = pd.read_csv(csv_path, low_memory=False)
    unknown = sorted(set(df["format_name"].dropna()) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unknown format names in corpus: {unknown}")

    df["date_utc"] = pd.to_datetime(df["date_created"], utc=True, errors="coerce")
    if df["date_utc"].isna().any():
        raise ValueError(f"{int(df['date_utc'].isna().sum())} rows have no parseable date_created")

    df["in_classified"] = _as_bool(df["in_classified_corpus"])
    df["label_index"] = df["format_name"].map({name: i for i, name in enumerate(CLASS_NAMES)})
    df["image_file"] = df["image_path"].map(resolve_image_path)
    return df


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Add `split` and the production-like title and side-feature columns.

    - train: every row created before TRAIN_CUTOFF (classified and catalog rows).
    - val / test: production-like rows only, i.e. classified rows whose preview is
      the API preview (`image_source == api_classified`), split by TEST_START.
    - excluded: everything else, including rows dated after the cutoff that are not
      production-like (for example PDF renders of classified reports).
    """
    out = df.copy()
    cut_train = pd.Timestamp(TRAIN_CUTOFF, tz="UTC")
    cut_test = pd.Timestamp(TEST_START, tz="UTC")
    production_like = out["in_classified"] & (out["image_source"] == "api_classified")

    split = pd.Series("excluded", index=out.index, dtype=object)
    split[out["date_utc"] < cut_train] = "train"
    split[production_like & (out["date_utc"] >= cut_train) & (out["date_utc"] < cut_test)] = "val"
    split[production_like & (out["date_utc"] >= cut_test)] = "test"
    out["split"] = split
    out["production_like"] = production_like

    # Title the live service sees: the pre-edit title for classified rows.
    has_pre_edit = out["in_classified"] & out["classify_title"].notna()
    out["title_input"] = np.where(has_pre_edit, out["classify_title"], out["title"])
    out["title_is_pre_edit"] = has_pre_edit

    # Weight used by some experiments; the released model trains on a balanced sample.
    out["sample_weight"] = np.where(out["in_classified"], CLASSIFIED_SAMPLE_WEIGHT, DEFAULT_SAMPLE_WEIGHT)

    # Side features the live service sees: classification-time values where available.
    out["has_file_input"] = np.where(out["in_classified"], out["classify_has_file"], out["has_file"])
    out["pagecount_input"] = np.where(
        out["in_classified"], out["classify_file_pagecount"], out["file_pagecount"]
    )
    return out


def validate_splits(df: pd.DataFrame) -> list[str]:
    """Return a list of problems; an empty list means the table is usable."""
    problems: list[str] = []
    used = df[df["split"] != "excluded"]
    missing = used[used["image_file"].map(lambda p: p is None or not Path(p).exists())]
    if len(missing):
        problems.append(f"{len(missing)} images used in splits do not exist on disk")
    for split in ("val", "test"):
        part = df[df["split"] == split]
        if (part["image_source"] != "api_classified").any():
            problems.append(f"{split} contains non-API previews")
        if part["classify_title"].isna().any():
            problems.append(f"{split} has rows without classify_title")
    if df.loc[df["split"] == "train", "label_index"].isna().any():
        problems.append("train rows without a label")
    return problems


def summarize(df: pd.DataFrame) -> dict:
    """Counts used in the README and in artifacts/metrics/split_summary.json."""
    summary: dict = {
        "rows_total": int(len(df)),
        "splits": df["split"].value_counts().reindex(SPLITS, fill_value=0).astype(int).to_dict(),
        "train_cutoff": TRAIN_CUTOFF,
        "test_start": TEST_START,
        "image_source_by_split": {
            s: df.loc[df["split"] == s, "image_source"].value_counts().astype(int).to_dict()
            for s in SPLITS
        },
        "classes_by_split": {
            s: df.loc[df["split"] == s, "format_name"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
            .astype(int)
            .to_dict()
            for s in ("train", "val", "test")
        },
        "title_is_pre_edit_share_by_split": {
            s: round(float(df.loc[df["split"] == s, "title_is_pre_edit"].mean()), 4)
            for s in ("train", "val", "test")
        },
        "problems": validate_splits(df),
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Stage A training table.")
    parser.add_argument("--csv", type=Path, default=IMAGE_CORPUS_CSV)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "training_table.csv")
    args = parser.parse_args(argv)

    df = assign_splits(load_corpus(args.csv))
    summary = summarize(df)
    if summary["problems"]:
        print("Problems found:")
        for p in summary["problems"]:
            print(f"  - {p}")
        raise SystemExit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        "report_id", "split", "production_like", "image_source", "image_file", "format_name",
        "label_index", "title_input", "title", "title_is_pre_edit", "date_utc", "source_id",
        "source_shortname",
        "has_file_input", "pagecount_input", "image_aspect", "language", "in_classified",
        "sample_weight",
    ]
    df[keep].to_csv(args.out, index=False)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("rows_total", "splits")}, indent=2))
    print(f"Wrote {args.out} and {METRICS_DIR / 'split_summary.json'}")


if __name__ == "__main__":
    main()
