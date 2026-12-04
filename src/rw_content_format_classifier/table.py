"""Training table, cached image features and cached title embeddings.

`load_table` joins `data/training_table.csv` with the cached MobileNetV4 features and checks
that both have the same rows. `title_matrices` returns the cached title embeddings.

Build order (see the README): `rwcf-build-dataset`, then `rwcf-extract-features`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import DATA_DIR
from rw_content_format_classifier.features import FEATURES_DIR
from rw_content_format_classifier.text import embed_column, title_model_input

# Title embeddings that can be built: (encoder, source column, cache tag).
TITLE_MATRICES = {
    "blink": ("blink", "title_model", "model_input"),
    "potion": ("potion", "title_model", "model_input"),
    "blink_noc": ("blink", "title_noc", "noc"),
    "blink_final": ("blink", "title", "final"),
}


def load_table() -> tuple[pd.DataFrame, np.ndarray]:
    """Training table (excluded rows dropped) and the aligned image features."""
    table = pd.read_csv(DATA_DIR / "training_table.csv", low_memory=False)
    table = table[table["split"] != "excluded"].reset_index(drop=True)
    rows = pd.read_csv(FEATURES_DIR / "rows.csv")
    if not (rows["report_id"].to_numpy() == table["report_id"].to_numpy()).all():
        raise RuntimeError("features/rows.csv does not match the training table; rerun features")
    image = np.load(FEATURES_DIR / "mobilenet_all.npy")
    if len(image) != len(table):
        raise RuntimeError("cached image features do not match the training table")

    return table, image


def title_matrices(table: pd.DataFrame, keys: tuple[str, ...] = ("blink",)) -> dict[str, np.ndarray]:
    """Title embeddings for the requested keys of TITLE_MATRICES, cached under data/embeddings/."""
    table = table.copy()
    table["title_model"] = title_model_input(table)
    # Same as the model input, but without corruption for training rows.
    table["title_noc"] = table["title_input"]
    out = {}
    for key in keys:
        encoder, column, tag = TITLE_MATRICES[key]
        out[key] = embed_column(table, column, encoder, tag=tag)
    return out
