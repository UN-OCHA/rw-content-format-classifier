"""Build the point-in-time source table for every row of the training table.

Input: data/training_table.csv (report_id, source_id, date_utc, split) and the catalog history.
Output: data/source_table.csv with report_id and the 11 smoothed format shares, log count
and unseen flag (see src/rw_content_format_classifier/source_table.py).

Run: PYTHONPATH=src:experiments python experiments/scripts/build_source_table.py
"""

from __future__ import annotations

import json

import pandas as pd

from rw_content_format_classifier.config import DATA_DIR, METRICS_DIR
from rwcf_experiments.source_table import SourceTable, load_catalog


def main() -> None:
    table = pd.read_csv(DATA_DIR / "training_table.csv", usecols=["report_id", "split", "source_id", "date_utc"],
                        low_memory=False)
    catalog = load_catalog()
    print(f"catalog rows {len(catalog)}, training table rows {len(table)}")
    source_table = SourceTable(catalog)
    feats = source_table.features(table["source_id"], table["date_utc"])
    out = pd.concat([table[["report_id"]].reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    path = DATA_DIR / "source_table.csv"
    out.to_csv(path, index=False)

    summary = {}
    for split in ("train", "val", "test"):
        m = (table["split"] == split).to_numpy()
        summary[split] = {
            "rows": int(m.sum()),
            "unseen_share": round(float(feats.loc[m, "src_unseen"].mean()), 4),
            "median_log_count": round(float(feats.loc[m, "src_log_count"].median()), 3),
        }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "source_table_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Wrote", path)


if __name__ == "__main__":
    main()
