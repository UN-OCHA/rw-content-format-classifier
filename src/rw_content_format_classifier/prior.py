"""Recent content-format prior for reports with a file (title-image-fusion).

The prior is the format mix of catalog reports that have a file and were created in the
last 12 full months (PRIOR_WINDOW_START to PRIOR_WINDOW_END). It is used twice:
- to correct the balanced model's probabilities back to what editors actually submit,
- to weight the evaluation set so its metrics describe the catalog mix, not the
  classified sample.

Output: artifacts/metrics/format_prior_recent.json (refresh it when the catalog changes).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import (
    CATALOG_CSV,
    CLASS_NAMES,
    METRICS_DIR,
    PRIOR_WINDOW_END,
    PRIOR_WINDOW_START,
)

PRIOR_JSON = METRICS_DIR / "format_prior_recent.json"


def prior_from_catalog(
    catalog: pd.DataFrame,
    start: str = PRIOR_WINDOW_START,
    end: str = PRIOR_WINDOW_END,
) -> np.ndarray:
    """Shares over CLASS_NAMES for catalog reports with a file created in [start, end)."""
    dates = pd.to_datetime(catalog["date_created"], utc=True, errors="coerce", format="mixed")
    in_window = (dates >= pd.Timestamp(start, tz="UTC")) & (dates < pd.Timestamp(end, tz="UTC"))
    has_file = catalog["has_file"].astype(int) == 1
    sample = catalog.loc[in_window & has_file, "format_name"]
    unknown = sorted(set(sample.dropna()) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unknown format names in catalog: {unknown}")
    counts = sample.value_counts().reindex(CLASS_NAMES, fill_value=0).to_numpy(dtype=float)
    if counts.sum() == 0:
        raise ValueError("No catalog reports with a file in the prior window")
    return counts / counts.sum()


def load_catalog(path=CATALOG_CSV) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["report_id", "format_name", "date_created", "has_file"], low_memory=False)


def build_prior() -> dict:
    catalog = load_catalog()
    shares = prior_from_catalog(catalog)
    dates = pd.to_datetime(catalog["date_created"], utc=True, errors="coerce", format="mixed")
    in_window = (dates >= pd.Timestamp(PRIOR_WINDOW_START, tz="UTC")) & (dates < pd.Timestamp(PRIOR_WINDOW_END, tz="UTC"))
    n = int((in_window & (catalog["has_file"].astype(int) == 1)).sum())
    out = {
        "population": "catalog reports with a file (has_file == 1)",
        "window": [PRIOR_WINDOW_START, PRIOR_WINDOW_END],
        "window_note": "12 full calendar months, end exclusive",
        "n_reports": n,
        "shares": {name: round(float(s), 5) for name, s in zip(CLASS_NAMES, shares)},
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PRIOR_JSON.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    out = build_prior()
    print(json.dumps(out, indent=2))
    print(f"Wrote {PRIOR_JSON}")


if __name__ == "__main__":
    main()
