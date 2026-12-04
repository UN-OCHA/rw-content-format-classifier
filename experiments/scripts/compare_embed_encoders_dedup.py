"""Compare potion vs blink body embeddings for near-duplicate threshold calibration.

Mirrors the live ReliefWeb near-duplicate matcher (body only, PlainTextNormalizer,
same-source ±4-day window, Jaccard / TF-IDF gates, embedding cosine at 0.92).

Reads:  data/nofile/table.csv
Writes: artifacts/metrics/embed_encoder_dedup_comparison.json
        data/nofile/emb_dedup_<encoder>.npy  (cached body embeddings)

Run: PYTHONPATH=src:experiments python experiments/scripts/compare_embed_encoders_dedup.py
"""

from __future__ import annotations

import html
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from model2vec import StaticModel
from model2vec.model import quantize_model

from rw_content_format_classifier.config import METRICS_DIR, REPO_ROOT
from rwcf_experiments.nofile import NOFILE_DIR, TABLE_CSV

# Production defaults from reliefweb_content_analyzer.settings.yml
LOOKBACK_DAYS = 4
MIN_BODY_CHARS = 200
MIN_LENGTH_RATIO = 0.85
JACCARD_THRESHOLD = 0.92
TFIDF_THRESHOLD = 0.70
EMBED_THRESHOLD = 0.92

ENCODERS = {
    "potion": "minishlab/potion-multilingual-128M",
    "blink": "minishlab/blink-multilingual-64M-int8",
}

# English stopwords from reliefweb_content_analyzer Stopwords.php (NLTK-adapted).
EN_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an", "and", "any",
    "are", "aren", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "couldn", "couldn't", "d", "did", "didn", "didn't",
    "do", "does", "doesn", "doesn't", "doing", "don", "don't", "down", "during", "each", "few",
    "for", "from", "further", "had", "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn",
    "isn't", "it", "it'd", "it'll", "it's", "its", "itself", "just", "ll", "m", "ma", "me",
    "mightn", "mightn't", "more", "most", "mustn", "mustn't", "my", "myself", "needn", "needn't",
    "no", "nor", "not", "now", "o", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shan't", "she",
    "she'd", "she'll", "she's", "should", "should've", "shouldn", "shouldn't", "so", "some",
    "such", "t", "than", "that", "that'll", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "ve", "very", "was", "wasn",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren", "weren't", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with", "won", "won't",
    "wouldn", "wouldn't", "y", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves",
}

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_REFLINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_REFDEF = re.compile(r"^\s*\[[^\]]+\]:\s+\S+.*$", re.M)
_CODE_FENCE = re.compile(r"```[\w]*\r?\n?([\s\S]*?)```")
_INLINE_CODE = re.compile(r"`([^`]+)`")
_TAG = re.compile(r"<[^>]+>")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?", re.M)
_LIST = re.compile(r"^\s{0,3}([*+-]|\d+[.)])\s+", re.M)
_HR = re.compile(r"^\s{0,3}([-*_]){3,}\s*$", re.M)
_STRONG = re.compile(r"(\*\*|__)(.*?)\1", re.S)
_EMPH = re.compile(r"(\*|_)([^*_]+)\1")
_STRIKE = re.compile(r"~~(.*?)~~", re.S)
_SPACE = re.compile(r"\s+", re.U)


def normalize_body(text: str) -> str:
    """Close port of PlainTextNormalizer::normalize (body markdown/HTML → plain text)."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if not text:
        return ""
    text = html.unescape(text)
    if "<" in text:
        text = _TAG.sub("", text)
        text = html.unescape(text)
    text = _CODE_FENCE.sub(r"\1", text)
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _REFLINK.sub(r"\1", text)
    text = _REFDEF.sub("", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _HEADING.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _LIST.sub("", text)
    text = _HR.sub("", text)
    text = _STRONG.sub(r"\2", text)
    text = _EMPH.sub(r"\2", text)
    text = _STRIKE.sub(r"\1", text)
    text = _SPACE.sub(" ", text).strip().lower()
    return text


def length_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    return min(la, lb) / max(la, lb) if max(la, lb) else 0.0


def word_shingles(text: str, n: int = 3) -> set[str]:
    words = text.split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: str, b: str, n: int = 3) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    sa, sb = word_shingles(a, n), word_shingles(b, n)
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa) + len(sb) - inter
    return inter / union if union else 0.0


def term_frequencies(text: str) -> Counter:
    counts: Counter = Counter()
    for token in text.split():
        if token in EN_STOPWORDS:
            continue
        counts[token] += 1
    return counts


def tfidf_cosine(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    tf_a, tf_b = term_frequencies(a), term_frequencies(b)
    if not tf_a or not tf_b:
        return 0.0
    vocab = set(tf_a) | set(tf_b)
    va, vb = {}, {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf = math.log((2 + 1) / (df + 1)) + 1.0
        va[term] = tf_a.get(term, 0) * idf
        vb[term] = tf_b.get(term, 0) * idf
    dot = sum(va[t] * vb[t] for t in va if t in vb)
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na and nb else 0.0


def load_reports() -> pd.DataFrame:
    df = pd.read_csv(
        TABLE_CSV,
        usecols=["report_id", "date", "source_id", "source_shortname", "body", "title_final"],
        low_memory=False,
    )
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date", "source_id", "body"]).copy()
    df["body_norm"] = df["body"].map(normalize_body)
    df = df[df["body_norm"].str.len() >= MIN_BODY_CHARS].reset_index(drop=True)
    df["source_id"] = df["source_id"].astype(int)
    df["report_id"] = df["report_id"].astype(int)
    return df


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Same-source pairs within LOOKBACK_DAYS (production window / source filter)."""
    rows = []
    ordered = df.sort_values(["source_id", "date"]).reset_index(drop=True)
    for _, group in ordered.groupby("source_id", sort=False):
        ids = group.index.to_numpy()
        dates = group["date"].to_numpy()
        j = 0
        for i in range(len(ids)):
            while j < len(ids) and (dates[j] - dates[i]) <= np.timedelta64(LOOKBACK_DAYS, "D"):
                j += 1
            for k in range(i + 1, j):
                rows.append((int(ids[i]), int(ids[k])))
    return pd.DataFrame(rows, columns=["i", "j"])


def embed_unique(texts: list[str], model: StaticModel, cache_path: Path, batch: int = 512) -> np.ndarray:
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(texts):
            return cached.astype(np.float32)
    out = np.zeros((len(texts), model.dim), dtype=np.float32)
    for start in range(0, len(texts), batch):
        chunk = texts[start : start + batch]
        out[start : start + len(chunk)] = model.encode(chunk).astype(np.float32)
        if start % (batch * 20) == 0:
            print(f"  encoded {min(start + batch, len(texts))}/{len(texts)}", flush=True)
    np.save(cache_path, out)
    return out


def cosine_pairs(emb: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    a, b = emb[i], emb[j]
    # vectors from model2vec with normalize=True are already unit length
    return np.sum(a * b, axis=1).astype(np.float32)


def threshold_agreement(a: np.ndarray, b: np.ndarray, thr: float) -> dict:
    da, db = a >= thr, b >= thr
    return {
        "n": int(len(a)),
        "a_positive": int(da.sum()),
        "b_positive": int(db.sum()),
        "agree": float((da == db).mean()),
        "both_pos": int((da & db).sum()),
        "a_only": int((da & ~db).sum()),
        "b_only": int((~da & db).sum()),
    }


def best_match_threshold(reference: np.ndarray, candidate: np.ndarray, target: float = EMBED_THRESHOLD) -> dict:
    """Find candidate threshold that best matches reference >= target decisions."""
    ref = reference >= target
    grid = np.linspace(0.70, 0.995, 296)
    best = None
    for thr in grid:
        pred = candidate >= thr
        agree = float((pred == ref).mean())
        # Youden-like: TPR - FPR on the reference-positive / negative split
        tp = int((pred & ref).sum())
        fn = int((~pred & ref).sum())
        fp = int((pred & ~ref).sum())
        tn = int((~pred & ~ref).sum())
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        score = agree
        row = {
            "threshold": round(float(thr), 4),
            "agree": round(agree, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "youden": round(tpr - fpr, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
        if best is None or row["agree"] > best["agree"] or (
            row["agree"] == best["agree"] and row["youden"] > best["youden"]
        ):
            best = row
    # also report the youden-maximising threshold
    best_youden = None
    for thr in grid:
        pred = candidate >= thr
        tp = int((pred & ref).sum())
        fn = int((~pred & ref).sum())
        fp = int((pred & ~ref).sum())
        tn = int((~pred & ~ref).sum())
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        row = {
            "threshold": round(float(thr), 4),
            "agree": round(float((pred == ref).mean()), 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "youden": round(tpr - fpr, 4),
        }
        if best_youden is None or row["youden"] > best_youden["youden"]:
            best_youden = row
    return {"match_agreement": best, "match_youden": best_youden, "reference_threshold": target}


def summarize_cosines(name: str, values: np.ndarray) -> dict:
    return {
        "name": name,
        "n": int(len(values)),
        "mean": round(float(values.mean()), 4),
        "median": round(float(np.median(values)), 4),
        "p05": round(float(np.percentile(values, 5)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "min": round(float(values.min()), 4),
        "max": round(float(values.max()), 4),
        "share_ge_0_92": round(float((values >= EMBED_THRESHOLD).mean()), 4),
    }


def main() -> None:
    print("Loading reports…", flush=True)
    df = load_reports()
    print(f"  {len(df)} reports with normalized body >= {MIN_BODY_CHARS} chars", flush=True)

    print("Building same-source ±4-day pairs…", flush=True)
    pairs = build_pairs(df)
    print(f"  {len(pairs)} pairs", flush=True)

    texts = df["body_norm"].tolist()
    i = pairs["i"].to_numpy()
    j = pairs["j"].to_numpy()

    print("Lexical gates…", flush=True)
    ratios = np.fromiter(
        (length_ratio(texts[a], texts[b]) for a, b in zip(i, j)), dtype=np.float32, count=len(pairs)
    )
    jacs = np.fromiter((jaccard(texts[a], texts[b]) for a, b in zip(i, j)), dtype=np.float32, count=len(pairs))
    tfidfs = np.fromiter(
        (tfidf_cosine(texts[a], texts[b]) for a, b in zip(i, j)), dtype=np.float32, count=len(pairs)
    )
    hard = (ratios >= MIN_LENGTH_RATIO) & (jacs >= JACCARD_THRESHOLD)
    soft_cand = (~hard) & (tfidfs >= TFIDF_THRESHOLD)
    neither = ~hard & ~soft_cand
    print(
        f"  hard(Jaccard)={int(hard.sum())} soft-cand(TF-IDF)={int(soft_cand.sum())} "
        f"neither={int(neither.sum())}",
        flush=True,
    )

    NOFILE_DIR.mkdir(parents=True, exist_ok=True)
    embeddings: dict[str, np.ndarray] = {}
    for key, repo_id in ENCODERS.items():
        print(f"Encoding with {key} ({repo_id})…", flush=True)
        model = StaticModel.from_pretrained(repo_id)
        print(f"  dtype={model.embedding.dtype} shape={model.embedding.shape}", flush=True)
        embeddings[key] = embed_unique(texts, model, NOFILE_DIR / f"emb_dedup_{key}.npy")
        if key == "potion":
            print("Encoding with potion-int8 (quantize_model)…", flush=True)
            model8 = quantize_model(model, quantize_to="int8")
            embeddings["potion_int8"] = embed_unique(
                texts, model8, NOFILE_DIR / "emb_dedup_potion_int8.npy"
            )

    cos: dict[str, np.ndarray] = {k: cosine_pairs(v, i, j) for k, v in embeddings.items()}

    def subset(mask: np.ndarray) -> dict:
        out = {}
        for name, vals in cos.items():
            out[name] = summarize_cosines(name, vals[mask])
        out["potion_vs_blink"] = threshold_agreement(cos["potion"][mask], cos["blink"][mask], EMBED_THRESHOLD)
        out["potion_vs_potion_int8"] = threshold_agreement(
            cos["potion"][mask], cos["potion_int8"][mask], EMBED_THRESHOLD
        )
        out["blink_threshold_matching_potion"] = best_match_threshold(cos["potion"][mask], cos["blink"][mask])
        if mask.any():
            out["pearson_potion_blink"] = round(
                float(np.corrcoef(cos["potion"][mask], cos["blink"][mask])[0, 1]), 4
            )
            out["pearson_potion_potion_int8"] = round(
                float(np.corrcoef(cos["potion"][mask], cos["potion_int8"][mask])[0, 1]), 4
            )
            out["median_abs_diff_potion_blink"] = round(
                float(np.median(np.abs(cos["potion"][mask] - cos["blink"][mask]))), 4
            )
            out["median_abs_diff_potion_potion_int8"] = round(
                float(np.median(np.abs(cos["potion"][mask] - cos["potion_int8"][mask]))), 4
            )
        return out

    results = {
        "settings": {
            "source": str(Path(TABLE_CSV).resolve().relative_to(REPO_ROOT)),
            "lookback_days": LOOKBACK_DAYS,
            "min_body_chars": MIN_BODY_CHARS,
            "min_length_ratio": MIN_LENGTH_RATIO,
            "jaccard_threshold": JACCARD_THRESHOLD,
            "tfidf_threshold": TFIDF_THRESHOLD,
            "embed_threshold": EMBED_THRESHOLD,
            "text": "normalized body only (production default; title not included)",
            "encoders": ENCODERS,
            "note": (
                "Pairs are same-source within ±4 days from the no-file body corpus. "
                "Hard/soft labels are lexical proxies for production gates, not editor-labelled duplicates."
            ),
        },
        "counts": {
            "reports": int(len(df)),
            "pairs": int(len(pairs)),
            "hard_jaccard": int(hard.sum()),
            "soft_tfidf_candidates": int(soft_cand.sum()),
            "neither": int(neither.sum()),
        },
        "all_pairs": subset(np.ones(len(pairs), dtype=bool)),
        "hard_jaccard_pairs": subset(hard),
        "soft_tfidf_candidates": subset(soft_cand),
        "neither_gate": subset(neither),
    }

    # Decision impact: soft candidates that potion confirms at 0.92
    soft_potion_pos = soft_cand & (cos["potion"] >= EMBED_THRESHOLD)
    soft_blink_pos = soft_cand & (cos["blink"] >= EMBED_THRESHOLD)
    results["soft_confirmation"] = {
        "soft_candidates": int(soft_cand.sum()),
        "potion_confirms": int(soft_potion_pos.sum()),
        "blink_confirms": int(soft_blink_pos.sum()),
        "both_confirm": int((soft_potion_pos & soft_blink_pos).sum()),
        "potion_only": int((soft_potion_pos & ~soft_blink_pos).sum()),
        "blink_only": int((~soft_potion_pos & soft_blink_pos).sum()),
        "agreement_on_soft_candidates": round(
            float(((cos["potion"][soft_cand] >= EMBED_THRESHOLD) == (cos["blink"][soft_cand] >= EMBED_THRESHOLD)).mean())
            if soft_cand.any()
            else 1.0,
            4,
        ),
    }

    # Hard pairs should almost always clear 0.92 under either encoder
    results["hard_confirmation"] = {
        "hard_pairs": int(hard.sum()),
        "potion_ge_0_92": int((hard & (cos["potion"] >= EMBED_THRESHOLD)).sum()),
        "blink_ge_0_92": int((hard & (cos["blink"] >= EMBED_THRESHOLD)).sum()),
        "potion_int8_ge_0_92": int((hard & (cos["potion_int8"] >= EMBED_THRESHOLD)).sum()),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / "embed_encoder_dedup_comparison.json"
    out_path.write_text(json.dumps(results, indent=2))
    print_summary(results)
    print(f"\nWrote {out_path}", flush=True)


def print_summary(results: dict) -> None:
    c = results["counts"]
    print("\n=== Counts ===")
    print(
        f"reports={c['reports']} pairs={c['pairs']} "
        f"hard={c['hard_jaccard']} soft-cand={c['soft_tfidf_candidates']} neither={c['neither']}"
    )
    for label in ("all_pairs", "hard_jaccard_pairs", "soft_tfidf_candidates", "neither_gate"):
        block = results[label]
        print(f"\n=== {label} (n={block['potion']['n']}) ===")
        for enc in ("potion", "potion_int8", "blink"):
            s = block[enc]
            print(
                f"  {enc:12s} median={s['median']:.3f} mean={s['mean']:.3f} "
                f"share>=0.92={s['share_ge_0_92']:.3f}"
            )
        pb = block["potion_vs_blink"]
        print(
            f"  potion vs blink @0.92: agree={pb['agree']:.4f} "
            f"potion_only={pb['a_only']} blink_only={pb['b_only']}"
        )
        pi = block["potion_vs_potion_int8"]
        print(
            f"  potion vs potion-int8 @0.92: agree={pi['agree']:.4f} "
            f"fp32_only={pi['a_only']} int8_only={pi['b_only']}"
        )
        best = block["blink_threshold_matching_potion"]["match_agreement"]
        print(
            f"  blink thr matching potion@0.92: {best['threshold']} "
            f"(agree={best['agree']:.4f}, TPR={best['tpr']:.3f}, FPR={best['fpr']:.3f})"
        )
        if "pearson_potion_blink" in block:
            print(
                f"  pearson potion/blink={block['pearson_potion_blink']} "
                f"potion/int8={block['pearson_potion_potion_int8']} "
                f"|Δ|med blink={block['median_abs_diff_potion_blink']} "
                f"|Δ|med int8={block['median_abs_diff_potion_potion_int8']}"
            )
    sc = results["soft_confirmation"]
    print("\n=== Soft confirmation (TF-IDF candidates, then embed >= 0.92) ===")
    print(
        f"  soft={sc['soft_candidates']} potion={sc['potion_confirms']} blink={sc['blink_confirms']} "
        f"both={sc['both_confirm']} potion_only={sc['potion_only']} blink_only={sc['blink_only']} "
        f"agree={sc['agreement_on_soft_candidates']}"
    )
    hc = results["hard_confirmation"]
    print("\n=== Hard Jaccard pairs clearing embed 0.92 ===")
    print(
        f"  hard={hc['hard_pairs']} potion={hc['potion_ge_0_92']} "
        f"blink={hc['blink_ge_0_92']} potion_int8={hc['potion_int8_ge_0_92']}"
    )


if __name__ == "__main__":
    main()
