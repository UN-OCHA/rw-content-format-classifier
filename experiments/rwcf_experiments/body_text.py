"""Report body helpers for the no-file model: markdown cleanup and the body-length block.

ReliefWeb's `body` field is markdown (bold datelines, lists, links). `clean_markdown` removes
the syntax but keeps the words, because the encoders are static token embeddings and would
otherwise spend tokens on `**`, `](http...)` and `#`.

`length_block` is the body-length analogue of the page-count block: coarse bins (one-hot)
plus log1p of the word count. The model standardizes the log column with the other inputs.
"""

from __future__ import annotations

import html
import re

import numpy as np

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_TAG = re.compile(r"<[^>]+>")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_LIST_OR_QUOTE = re.compile(r"^\s*(?:>\s*)+|^\s*(?:[-*+]|\d+[.)])\s+", re.M)
_EMPHASIS = re.compile(r"\*+|__|`")

# Bins: empty, 1-50, 51-150, 151-400, 401-1000, 1001-2500, 2501+ words.
LENGTH_EDGES = np.array([0, 50, 150, 400, 1000, 2500])
LENGTH_BIN_NAMES = ("empty", "1-50", "51-150", "151-400", "401-1000", "1001-2500", "2501+")


def clean_markdown(text: str | float | None) -> str:
    """Plain text on one line: links keep their label, images, URLs, tags and markup are removed."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _LIST_OR_QUOTE.sub("", text)
    text = _EMPHASIS.sub("", text)
    return " ".join(html.unescape(text).split())


def word_count(text: str) -> int:
    return len(text.split()) if isinstance(text, str) else 0


def length_bin(words: np.ndarray) -> np.ndarray:
    """Bin index 0..6 for each word count (0 words is its own bin)."""
    return np.searchsorted(LENGTH_EDGES, np.asarray(words), side="left")


def length_block(words: np.ndarray) -> np.ndarray:
    """One-hot length bins (7 columns) followed by log1p(words)."""
    words = np.asarray(words, dtype=float)
    onehot = np.zeros((len(words), len(LENGTH_BIN_NAMES)))
    onehot[np.arange(len(words)), length_bin(words)] = 1.0
    return np.hstack([onehot, np.log1p(words)[:, None]])


def first_words(text: str, n: int) -> str:
    """The first `n` words of a cleaned text."""
    return " ".join(text.split()[:n])
