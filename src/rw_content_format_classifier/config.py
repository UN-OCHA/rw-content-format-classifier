"""Paths, class order and split parameters for the title-image-fusion model.

All data lives under ``data/`` (git-ignored). Set ``RWCF_DATA_DIR`` to keep it elsewhere.

::

    data/catalog.csv                        every report with a title (rwcf-fetch-catalog)
    data/exports/report-final-classify-corpus-*.jsonl
                                            classified reports, exported from Drupal (drupal/)
    data/api_fields.jsonl                   API metadata snapshot (rwcf-fetch-previews)
    data/images/<image source>/<id>.png     report preview images
    data/image-corpus.csv                   one row per report with an image (rwcf-build-corpus)
    data/training_table.csv                 corpus plus splits (rwcf-build-dataset)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("RWCF_DATA_DIR", REPO_ROOT / "data"))
IMAGES_DIR = DATA_DIR / "images"
EXPORTS_DIR = DATA_DIR / "exports"
CATALOG_CSV = DATA_DIR / "catalog.csv"
API_FIELDS_JSONL = DATA_DIR / "api_fields.jsonl"
IMAGE_CORPUS_CSV = DATA_DIR / "image-corpus.csv"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

# Where a preview image came from. Each source has its own folder under data/images/.
#  - api_classified: API preview of a report in the classified export (what the live service sees)
#  - api_catalog:    API preview of a report sampled from the catalog
#  - pdf_render:     preview rendered locally from the report's PDF (older data, not refetched)
IMAGE_SOURCES = ("api_classified", "api_catalog", "pdf_render")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

# Released model. Bump MODEL_VERSION when the model changes: MAJOR for a new recipe (blocks,
# encoders, preprocessing), MINOR for a retrain on new data, PATCH for a packaging fix.
MODEL_NAME = "title-image-fusion"
MODEL_VERSION = "1.0.0"
INFER_DIR = ARTIFACTS_DIR / "infer" / MODEL_NAME  # inference bundle for ocha_ai_helper

# Order of the model's output classes.
CLASS_NAMES: list[str] = [
    "News and Press Release",
    "Situation Report",
    "Map",
    "Infographic",
    "Analysis",
    "Other",
    "Assessment",
    "Manual and Guideline",
    "Appeal",
    "UN Document",
    "Evaluation and Lessons Learned",
]

# Time-based split. Parameters, not rules.
TRAIN_CUTOFF = "2026-04-01"  # train: all rows created before this date
TEST_START = "2026-07-01"  # val: [TRAIN_CUTOFF, TEST_START); test: from TEST_START on

# Image preprocessing.
IMAGE_SIZE = 224
LETTERBOX_FILL = (255, 255, 255)  # pages are white
MOBILENET_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"

# Title encoders. blink is the released one, potion is an ablation arm.
TITLE_ENCODERS = {
    "blink": "minishlab/blink-multilingual-64M-int8",
    "potion": "minishlab/potion-multilingual-128M",
}

# Side features.
ASPECT_CLIP = (0.2, 3.0)
MIN_SOURCE_COUNT = 5  # sources with fewer training rows fall into the UNK bucket
PAGE_BIN_EDGES = [1, 2, 3, 5, 10, 20, 50]  # bins: 1, 2, 3-4, 5-9, 10-19, 20-49, 50+

# Sample weight used by some experiments: classified reports count fully, catalog and
# rendered rows less. The released model is trained on a balanced sample and ignores it.
CLASSIFIED_SAMPLE_WEIGHT = 1.0
DEFAULT_SAMPLE_WEIGHT = 0.4

# Title corruption for training rows whose only title is the final one.
# Edit shares come from the 8,697 real classify_title -> title pairs: appended suffixes ~9%,
# word added or removed ~15%, case ~2.5%, truncation ~1.7%, rewrites ~78% (not simulated).
# The probabilities below are a proxy, not a fit.
CORRUPT_PROBABILITY = 0.66  # share of classified titles that editors change
CORRUPT_OPS = {"suffix": 0.30, "word_dropout": 0.30, "truncate": 0.20, "case": 0.20}
CORRUPT_SEED = 42

# Model recipe (balanced training + prior correction). Population: reports with a file
# and a thumbnail; `has_file` is dropped as a feature because every kept row has a file.
# Recent format mix for the prior: reports with a file created in these 12 full months.
PRIOR_WINDOW_START = "2025-11-01"
PRIOR_WINDOW_END = "2026-11-01"  # exclusive
BALANCED_PER_CLASS = 3000  # cap per format in the balanced training sample
BALANCED_SEEDS = (0, 1, 2)
IMAGE_PCA_DIM = 64


def image_path(image_source: str, report_id: int, suffix: str = ".png") -> Path:
    """Where the preview of a report from a given source is stored."""
    return IMAGES_DIR / image_source / f"{int(report_id)}{suffix}"


def resolve_image_path(path: str | float | None) -> Path | None:
    """Absolute path of an image recorded in the corpus (stored relative to ``data/``)."""
    if not isinstance(path, str) or not path:
        return None
    candidate = Path(path)
    return candidate if candidate.is_absolute() else DATA_DIR / candidate
