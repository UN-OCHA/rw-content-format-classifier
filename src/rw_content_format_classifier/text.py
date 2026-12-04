"""Title inputs and cached title embeddings.

- `title_model_input`: the title the model is trained and evaluated on. Classified rows use
  the pre-edit `classify_title`. Other training rows only have the final title, so a
  corrupted copy of it is used instead (fixed seed, one copy per row, so it can be cached).
- `embed_column`: Model2Vec embeddings of a title column, computed once per unique text and
  cached to data/embeddings/.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import (
    CORRUPT_OPS,
    CORRUPT_PROBABILITY,
    CORRUPT_SEED,
    DATA_DIR,
    TITLE_ENCODERS,
)

EMBEDDINGS_DIR = DATA_DIR / "embeddings"
_WORD = re.compile(r"\S+")


def corrupt_title(title: str, source_shortname: str | float | None, rng: np.random.Generator) -> str:
    """Apply one random edit, mimicking how editors change a classified title.

    With probability 1 - CORRUPT_PROBABILITY the title is returned unchanged, matching the
    share of classified titles that editors leave alone.
    """
    if not isinstance(title, str) or not title.strip():
        return title
    if rng.random() >= CORRUPT_PROBABILITY:
        return title

    ops = list(CORRUPT_OPS)
    weights = np.array([CORRUPT_OPS[o] for o in ops], dtype=float)
    op = ops[rng.choice(len(ops), p=weights / weights.sum())]
    words = _WORD.findall(title)

    if op == "suffix":
        if isinstance(source_shortname, str) and source_shortname.strip():
            return f"{title} | {source_shortname.strip()}"
        return f"{title} [EN]"
    if op == "word_dropout":
        if len(words) < 3:
            return title
        keep = rng.random(len(words)) >= 0.15
        kept = [w for w, k in zip(words, keep) if k]
        return " ".join(kept) if kept else title
    if op == "truncate":
        if len(words) < 4:
            return title
        n = max(2, int(round(len(words) * rng.uniform(0.6, 0.9))))
        return " ".join(words[:n])
    if op == "case":
        return title.upper() if rng.random() < 0.5 else title.lower()
    raise ValueError(f"unknown corruption op {op}")


def title_model_input(df: pd.DataFrame, seed: int = CORRUPT_SEED) -> pd.Series:
    """Title used by the model. Corruption is applied to training rows without a pre-edit title."""
    rng = np.random.default_rng(seed)
    out = df["title_input"].copy()
    needs_corruption = (df["split"] == "train") & (~df["title_is_pre_edit"].astype(bool))
    for idx in df.index[needs_corruption]:
        out.at[idx] = corrupt_title(df.at[idx, "title"], df.at[idx, "source_shortname"], rng)
    return out


_MODEL_CACHE: dict[str, object] = {}


def _load_encoder(key: str):
    from model2vec import StaticModel

    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = StaticModel.from_pretrained(TITLE_ENCODERS[key])
    return _MODEL_CACHE[key]


def embed_column(df: pd.DataFrame, column: str, encoder: str, tag: str | None = None) -> np.ndarray:
    """Embed `df[column]` with `encoder` ("blink" or "potion"), caching the result on disk."""
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    name = tag or column
    path = EMBEDDINGS_DIR / f"{encoder}_{name}.npy"
    ids_path = path.with_suffix(".ids.npy")  # report ids the cached rows belong to
    ids = df["report_id"].to_numpy() if "report_id" in df.columns else None
    if path.exists():
        cached = np.load(path)
        same_rows = ids is None or (ids_path.exists() and np.array_equal(np.load(ids_path), ids))
        if cached.shape[0] == len(df) and same_rows:
            return cached

    texts = df[column].fillna("").astype(str)
    unique = texts.unique()
    vectors = _load_encoder(encoder).encode(list(unique)).astype(np.float32)
    lookup = pd.Series(range(len(unique)), index=unique)
    out = vectors[lookup.loc[texts].to_numpy()]
    np.save(path, out)
    if ids is not None:
        np.save(ids_path, ids)
    return out
