"""Point-in-time source -> format table, built from catalog history (labels only, no images).

For a report from source s created at time t, the features use only catalog reports that
- come from the same source s, and
- were created strictly before t (so the report itself, and anything later, is never used).

Each earlier report counts with weight 0.5 ** (age / HALF_LIFE_DAYS), so recent behaviour
dominates. The source's decayed format counts are shrunk toward the global decayed mix with
strength SHRINK_K. Features per row: the 11-format distribution, log1p of the decayed count,
and an `unseen` flag (no earlier report from this source).

Queries are answered from cumulative sums per source, so building the table for ~58k rows
takes seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rw_content_format_classifier.config import CATALOG_CSV, CLASS_NAMES

HALF_LIFE_DAYS = 365.0  # one-year half-life
SHRINK_K = 10.0  # pseudo-count of the global mix
SECONDS_PER_DAY = 86400.0
K = len(CLASS_NAMES)


def to_ns(series: pd.Series) -> np.ndarray:
    """Timezone-aware datetimes as int64 nanoseconds since the epoch (UTC)."""
    utc = pd.to_datetime(series, utc=True, format="mixed")
    return utc.dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]").astype("int64")


def load_catalog(path=CATALOG_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["report_id", "format_name", "date_created", "source_id"], low_memory=False)
    unknown = sorted(set(df["format_name"].dropna()) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unknown format names in catalog: {unknown}")
    df["date"] = pd.to_datetime(df["date_created"], utc=True, errors="coerce", format="mixed")
    if df["date"].isna().any():
        raise ValueError("catalog has unparseable dates")
    return df


@dataclass
class _Group:
    times: np.ndarray  # sorted report times, int64 nanoseconds
    cum: np.ndarray  # (n + 1, K) cumulative decayed one-hot counts, first row zero


def _cumulative(times: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> _Group:
    order = np.argsort(times, kind="stable")
    onehot = np.zeros((len(times), K))
    onehot[np.arange(len(times)), labels] = 1.0
    cum = np.vstack([np.zeros((1, K)), np.cumsum(onehot[order] * weights[order, None], axis=0)])
    return _Group(times=times[order], cum=cum)


class SourceTable:
    """Fit on catalog history; query with (source_id, created time) pairs."""

    def __init__(self, catalog: pd.DataFrame, half_life_days: float = HALF_LIFE_DAYS, shrink_k: float = SHRINK_K):
        self.half_life = float(half_life_days)
        self.shrink_k = float(shrink_k)
        times = to_ns(catalog["date_created"])
        self.t0_ns = int(times.max())
        self.labels_all = catalog["format_name"].map({n: i for i, n in enumerate(CLASS_NAMES)}).to_numpy().astype(int)
        self.weight_all = self._weight(times)  # decay relative to t0, so ratios are exact
        self.global_group = _cumulative(times, self.labels_all, self.weight_all)

        has_src = catalog["source_id"].notna().to_numpy()
        src = catalog.loc[has_src, "source_id"].astype("int64").to_numpy()
        self.groups: dict[int, _Group] = {}
        sub_times = times[has_src]
        sub_labels = self.labels_all[has_src]
        sub_weights = self.weight_all[has_src]
        for s in np.unique(src):
            m = src == s
            self.groups[int(s)] = _cumulative(sub_times[m], sub_labels[m], sub_weights[m])

    def _weight(self, times_ns: np.ndarray) -> np.ndarray:
        if np.isinf(self.half_life):
            return np.ones(len(times_ns))
        age_days = (self.t0_ns - times_ns) / 1e9 / SECONDS_PER_DAY
        return 0.5 ** (age_days / self.half_life)

    def features(self, source_ids: pd.Series, created: pd.Series) -> pd.DataFrame:
        """One row per query: 11 smoothed format shares, log1p(decayed count), unseen flag."""
        t = to_ns(created)
        a_q = self._weight(t)
        out = np.zeros((len(t), K + 2))
        for i, (s, tq, aq) in enumerate(zip(source_ids.to_numpy(), t, a_q)):
            g_all = self.global_group
            jg = np.searchsorted(g_all.times, tq, side="left")
            glob = g_all.cum[jg] / aq  # decayed global counts before tq, in units of the query's weight
            p_glob = glob / glob.sum() if glob.sum() > 0 else np.full(K, 1.0 / K)

            g = self.groups.get(int(s)) if not pd.isna(s) else None
            if g is None:
                counts, n_raw = np.zeros(K), 0
            else:
                j = np.searchsorted(g.times, tq, side="left")
                counts, n_raw = g.cum[j] / aq, int(j)
            n = counts.sum()
            p = (counts + self.shrink_k * p_glob) / (n + self.shrink_k)
            out[i, :K] = p
            out[i, K] = np.log1p(n)
            out[i, K + 1] = float(n_raw == 0)
        cols = [f"src_p_{c}" for c in CLASS_NAMES] + ["src_log_count", "src_unseen"]
        return pd.DataFrame(out, columns=cols, index=source_ids.index)
