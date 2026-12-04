"""Side features encoded from training rows only.

Groups, so the ablation ladder can add them one at a time:
- file:   has_file, page-count bins (none / missing / 1 / 2 / 3-4 / 5-9 / 10-19 / 20-49 / 50+),
          standardized log1p(pages)
- aspect: standardized log of the preview aspect ratio, clipped to ASPECT_CLIP
- source: one-hot over sources with at least MIN_SOURCE_COUNT training rows, plus UNK
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import (
    ASPECT_CLIP,
    MIN_SOURCE_COUNT,
    PAGE_BIN_EDGES,
)

PAGE_BIN_NAMES = ["p1", "p2", "p3_4", "p5_9", "p10_19", "p20_49", "p50plus"]


def _page_bin(pages: float) -> int:
    """Index into PAGE_BIN_NAMES for a page count (1, 2, 3-4, 5-9, 10-19, 20-49, 50+)."""
    for i, edge in enumerate(PAGE_BIN_EDGES):
        upper = PAGE_BIN_EDGES[i + 1] if i + 1 < len(PAGE_BIN_EDGES) else np.inf
        if pages < upper:
            return i
    return len(PAGE_BIN_EDGES) - 1


class SideFeatures:
    """Fit on training rows; transform any rows."""

    def fit(self, df: pd.DataFrame) -> "SideFeatures":
        train = df[df["split"] == "train"]
        pages = train["pagecount_input"].astype(float)
        has_pages = pages.notna() & (train["has_file_input"] == 1)
        log_pages = np.log1p(pages[has_pages])
        self.log_pages_mean_ = float(log_pages.mean()) if len(log_pages) else 0.0
        self.log_pages_std_ = float(log_pages.std() or 1.0)

        aspect = np.log(train["image_aspect"].astype(float).clip(*ASPECT_CLIP))
        self.aspect_mean_ = float(aspect.mean())
        self.aspect_std_ = float(aspect.std() or 1.0)

        counts = train["source_id"].dropna().astype(str).value_counts()
        self.sources_ = sorted(counts[counts >= MIN_SOURCE_COUNT].index.tolist())
        self.source_index_ = {s: i for i, s in enumerate(self.sources_)}
        return self

    def transform(self, df: pd.DataFrame, groups=("file", "aspect", "source")) -> np.ndarray:
        blocks = []
        n = len(df)
        if "file" in groups:
            has_file = (df["has_file_input"] == 1).to_numpy()
            pages = df["pagecount_input"].astype(float).to_numpy()
            bins = np.zeros((n, len(PAGE_BIN_NAMES) + 2))  # + none, + missing
            for i in range(n):
                if not has_file[i]:
                    bins[i, 0] = 1  # none: no file attached
                elif np.isnan(pages[i]):
                    bins[i, 1] = 1  # missing: file with no page count
                else:
                    bins[i, 2 + _page_bin(pages[i])] = 1
            log_pages = np.where(
                has_file & ~np.isnan(pages), (np.log1p(np.nan_to_num(pages)) - self.log_pages_mean_) / self.log_pages_std_, 0.0
            )
            blocks += [has_file.astype(float)[:, None], bins, log_pages[:, None]]
        if "aspect" in groups:
            asp = np.log(df["image_aspect"].astype(float).clip(*ASPECT_CLIP).to_numpy())
            blocks.append(((asp - self.aspect_mean_) / self.aspect_std_)[:, None])
        if "source" in groups:
            onehot = np.zeros((n, len(self.sources_) + 1))  # last column is UNK
            for i, s in enumerate(df["source_id"].astype(str).to_numpy()):
                onehot[i, self.source_index_.get(s, len(self.sources_))] = 1
            blocks.append(onehot)
        return np.hstack(blocks) if blocks else np.zeros((n, 0))
