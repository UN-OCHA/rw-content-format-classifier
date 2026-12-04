"""Within-source patterns: non-News vs News reports without a file, for the top non-News sources.

Data: the editor-revised no-file corpus (the classified export, final revision
fields). Every comparison is inside one source, so a publisher's habits do not get mistaken for
a format signal. For each of the top sources by non-News count:

- body cues (markdown structure, phrasing, datelines), title cues (series numbers, colons,
  question marks, years, analysis and news wording), body length, title length, non-English
- Fisher exact test per (source, feature), Benjamini-Hochberg correction across all tests
- distinctive title words (common in non-News, rare in News from the same source)

Consistency check: the direction of each body cue in the 2016-2025 API history (raw markdown,
data/nofile/api_reports.jsonl), compared with the direction in the corpus. The API News side is a
per-year sample, so its counts are smaller.

Writes: artifacts/metrics/within_source_patterns.json

Run: PYTHONPATH=src:experiments python experiments/scripts/within_source_patterns.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from rw_content_format_classifier.classified_export import find_export
from rw_content_format_classifier.config import METRICS_DIR
from rwcf_experiments.nofile import API_JSONL

NEWS = "News and Press Release"
TOP_N = 10
MIN_PER_GROUP = 3
TITLE_STOP = set("the and for of in on to a an with from by at as is are be its their this that new after amid".split())

BODY_CUES = {
    "headings": r"(?m)^\s{0,3}#{1,6}\s",
    "bullets": r"(?m)^\s*[-*+]\s",
    "numbered_list": r"(?m)^\s*\d+[.)]\s",
    "markdown_links": r"\]\(",
    "bold": r"\*\*",
    "figure_or_table_ref": r"(?i)\b(figure|table|annex)\s+\d",
    "key_messages": r"(?i)key messages?",
    "this_report": r"(?i)\bthis report\b",
    "read_more": r"(?i)read more",
    "quote_said": r"\bsaid\b",
    "media_contact": r"(?i)media (contact|enquir|inquir)",
    "for_more_information": r"(?i)for more (information|details)",
    "as_of_date": r"(?i)\bas of\b",
    "dateline": r"(?m)^\**[A-Z][A-Za-z .]+,\s*\d{1,2}\s+[A-Za-z]+\s+\d{4}",
    "end_marker": r"(?im)^\s*(ends|###)\s*$",
}
TITLE_CUES = {
    "title_series_or_update": r"(?i)\b(no\.?|number|vol\.?|issue|edition|week)\s*\d+|\b(update|bulletin|sitrep|snapshot|flash)\b",
    "title_colon": r":",
    "title_question": r"\?",
    "title_year": r"\b20\d{2}\b",
    "title_analysis_word": r"(?i)\b(analysis|assessment|review|trends|outlook|lessons|findings|evaluation|guidance|framework)\b",
    "title_news_verb": r"(?i)\b(urges|calls|warns|appeals|welcomes|condemns|says|launches|announces)\b",
}


def bh_adjust(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values; NaN p-values stay NaN."""
    q = pd.Series(np.nan, index=p.index)
    ok = p.dropna().sort_values()
    m = len(ok)
    if m == 0:
        return q
    adj = ok.to_numpy() * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    q.loc[ok.index] = np.minimum(adj, 1.0)
    return q


def corpus_path() -> Path:
    return find_export()


def load_corpus() -> pd.DataFrame:
    df = pd.read_json(corpus_path(), lines=True, dtype=False)
    df = df[df["final_has_file"].astype(str) == "0"].copy()
    out = pd.DataFrame(
        {
            "source": df["final_source_shortname"].fillna("").astype(str).str.strip().replace("", "(none)"),
            "format": df["final_content_format_name"].fillna("").astype(str),
            "title": df["final_title"].fillna("").astype(str),
            "body": df["final_body"].fillna("").astype(str),
            "language": df["final_language_name"].fillna("").astype(str),
        }
    ).reset_index(drop=True)
    out["nn"] = out["format"] != NEWS
    return out


def load_api() -> pd.DataFrame:
    rows = [json.loads(line) for line in API_JSONL.open(encoding="utf-8") if line.strip()]
    rows = [r for r in rows if not r.get("missing")]
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "source": df["source_shortname"].fillna("").astype(str).str.strip().replace("", "(none)"),
            "format": df["format"].fillna("").astype(str),
            "body": df["body"].fillna("").astype(str),
        }
    ).reset_index(drop=True)
    out["nn"] = out["format"] != NEWS
    return out


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for name, pattern in BODY_CUES.items():
        f[name] = df["body"].str.contains(pattern, regex=True)
    words = df["body"].str.split().str.len().fillna(0)
    f["body_over_500_words"] = words > 500
    f["body_under_150_words"] = words <= 150
    if "title" in df:
        for name, pattern in TITLE_CUES.items():
            f[name] = df["title"].str.contains(pattern, regex=True)
        f["title_over_15_words"] = df["title"].str.split().str.len().fillna(0) > 15
    if "language" in df:
        lang = df["language"].str.lower()
        f["non_english"] = (lang != "english") & (lang != "")
    return f


def within_source_tests(df: pd.DataFrame, feats: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    rows = []
    for src in sources:
        mask = (df["source"] == src).to_numpy()
        nn = (df["nn"].to_numpy() & mask)
        news = (~df["nn"].to_numpy() & mask)
        n_nn, n_news = int(nn.sum()), int(news.sum())
        for name in feats.columns:
            vals = feats[name].to_numpy()
            a, b = int(vals[nn].sum()), int(vals[news].sum())
            p = np.nan
            if n_nn >= MIN_PER_GROUP and n_news >= MIN_PER_GROUP:
                p = float(fisher_exact([[a, n_nn - a], [b, n_news - b]])[1])
            rows.append(
                {
                    "source": src,
                    "feature": name,
                    "nn_hits": a,
                    "nn_n": n_nn,
                    "news_hits": b,
                    "news_n": n_news,
                    "nn_rate": round(a / n_nn, 3) if n_nn else None,
                    "news_rate": round(b / n_news, 3) if n_news else None,
                    "p": p,
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = bh_adjust(out["p"])
    return out


def pooled_direction(tests: pd.DataFrame) -> pd.DataFrame:
    """Per feature: the pooled non-News and News rates over sources, and how many sources agree."""
    rows = []
    for name, grp in tests.groupby("feature"):
        testable = grp[(grp["nn_n"] >= MIN_PER_GROUP) & (grp["news_n"] >= MIN_PER_GROUP)]
        nn_rate = grp["nn_hits"].sum() / max(grp["nn_n"].sum(), 1)
        news_rate = grp["news_hits"].sum() / max(grp["news_n"].sum(), 1)
        sign = np.sign(nn_rate - news_rate)
        agree = int((np.sign(testable["nn_rate"] - testable["news_rate"]) == sign).sum()) if sign != 0 else 0
        rows.append(
            {
                "feature": name,
                "pooled_nn_rate": round(float(nn_rate), 3),
                "pooled_news_rate": round(float(news_rate), 3),
                "direction": "non-News" if sign > 0 else ("News" if sign < 0 else "none"),
                "sources_testable": int(len(testable)),
                "sources_same_direction": agree,
            }
        )
    return pd.DataFrame(rows).sort_values("pooled_nn_rate", ascending=False)


STOP = TITLE_STOP


def title_tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z\-]{2,}", title.lower()) if w not in STOP}


def distinctive_title_words(df: pd.DataFrame, src: str, min_nn_share: float = 0.2, min_ratio: float = 3.0) -> list[dict]:
    s = df[df["source"] == src]
    nn, news = s[s["nn"]], s[~s["nn"]]
    if len(nn) < MIN_PER_GROUP or len(news) < MIN_PER_GROUP:
        return []
    cnn = Counter()
    for t in nn["title"]:
        cnn.update(title_tokens(t))
    cnews = Counter()
    for t in news["title"]:
        cnews.update(title_tokens(t))
    found = []
    for word, c in cnn.items():
        share_nn = c / len(nn)
        share_news = cnews.get(word, 0) / len(news)
        if share_nn >= min_nn_share and share_nn >= min_ratio * share_news:
            found.append({"word": word, "nn_titles": c, "news_titles": cnews.get(word, 0)})
    found.sort(key=lambda x: (-x["nn_titles"], x["word"]))
    return found[:6]


def api_consistency(api: pd.DataFrame, sources: list[str], body_names: list[str], corpus_sign: dict[str, int]) -> dict:
    feats = features(api)[body_names]
    tests = within_source_tests(api, feats, sources)
    testable = tests[(tests["nn_n"] >= MIN_PER_GROUP) & (tests["news_n"] >= MIN_PER_GROUP)].copy()
    testable["api_sign"] = np.sign(testable["nn_rate"] - testable["news_rate"])
    testable["corpus_sign"] = testable["feature"].map(corpus_sign)
    matched = testable[testable["api_sign"] != 0]
    agree = int((matched["api_sign"] == matched["corpus_sign"]).sum())
    return {
        "testable_pairs": int(len(matched)),
        "same_direction_as_corpus": agree,
        "share_same_direction": round(agree / len(matched), 3) if len(matched) else None,
        "rows": testable[["source", "feature", "nn_n", "news_n", "nn_rate", "news_rate"]].to_dict("records"),
    }


def main() -> None:
    df = load_corpus()
    nn_counts = df[df["nn"]]["source"].value_counts()
    sources = nn_counts.head(TOP_N).index.tolist()
    print(f"Corpus no-file rows: {len(df)}, non-News: {int(df['nn'].sum())}")
    print("Top sources by non-News count:", nn_counts.head(TOP_N).to_dict(), "\n")

    feats = features(df)
    tests = within_source_tests(df, feats, sources)
    pooled = pooled_direction(tests)

    sig = tests[(tests["q"] < 0.05)].sort_values(["q", "source"])
    print(f"Within-source tests: {int(tests['p'].notna().sum())} testable; {len(sig)} with q < 0.05")
    print(sig[["source", "feature", "nn_rate", "news_rate", "nn_n", "news_n", "q"]].to_string(index=False))

    print("\nPooled over the top sources (non-News vs News rates; how many sources agree):")
    print(pooled.to_string(index=False))

    print("\nDistinctive title words (non-News titles, rare in News from the same source):")
    words = {src: distinctive_title_words(df, src) for src in sources}
    for src in sources:
        print(f"  {src}: {[(w['word'], w['nn_titles'], w['news_titles']) for w in words[src]]}")

    body_names = list(BODY_CUES) + ["body_over_500_words", "body_under_150_words"]
    corpus_sign = {
        row["feature"]: int(np.sign(row["pooled_nn_rate"] - row["pooled_news_rate"]))
        for _, row in pooled.iterrows()
        if row["feature"] in body_names
    }
    api = load_api()
    api_check = api_consistency(api, sources, body_names, corpus_sign)
    print(
        f"\nAPI history check (body features, same sources): {api_check['same_direction_as_corpus']} of "
        f"{api_check['testable_pairs']} testable source-feature pairs point the same way as the corpus "
        f"({api_check['share_same_direction']})"
    )

    out = {
        "scope": "editor-revised no-file corpus, top non-News sources, within-source comparisons",
        "sources": sources,
        "source_nn_counts": {s: int(nn_counts[s]) for s in sources},
        "corpus_rows": int(len(df)),
        "corpus_non_news": int(df["nn"].sum()),
        "significant_within_source": sig.drop(columns=["p"]).to_dict("records"),
        "all_tests": tests.drop(columns=["p"]).to_dict("records"),
        "pooled_direction": pooled.to_dict("records"),
        "distinctive_title_words": words,
        "api_consistency": {k: v for k, v in api_check.items() if k != "rows"},
        "api_consistency_rows": api_check["rows"],
        "note": "Exploratory. Multiple comparisons are corrected with Benjamini-Hochberg (q < 0.05) across all within-source tests.",
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "within_source_patterns.json"
    path.write_text(json.dumps(out, indent=2, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else str(o)))
    print("Wrote", path)


if __name__ == "__main__":
    main()
