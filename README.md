# title-image-fusion: ReliefWeb content-format classifier

Predicts one of the **11 ReliefWeb content formats** of a report **that has a file**, from the file's preview image, the title and the page count. One standardized logistic regression sits on three inputs:

- the title, embedded with a frozen static encoder (`minishlab/blink-multilingual-64M-int8`, 256 dimensions),
- the page count (a "missing" flag, 7 page-range bins and standardized log pages),
- the preview image, as frozen MobileNetV4-small features reduced to 64 dimensions by PCA (Principal Component Analysis).

It is trained on a balanced sample (at most 3,000 reports per format), and its probabilities are then moved back to the recent catalog mix of reports with a file (prior correction).

**Current release: `title-image-fusion` 1.0.0.** It is exported as a small bundle (about 10 MB) that `ocha_ai_helper` can serve without torch or scikit-learn.

Where it fits: ReliefWeb first runs a UN Document symbol finder; a report with a file then goes to this model; a report without a file is handled by source-history heuristics (about 97% of them are News and Press Release). Those heuristics are not in this repo.

Formats, in model order: News and Press Release, Situation Report, Map, Infographic, Analysis, Other, Assessment, Manual and Guideline, Appeal, UN Document, Evaluation and Lessons Learned.

## Results (1.0.0)

Fit on the train split only (32,196 balanced rows, seed 0), scored on classified reports with a file, weighted to the catalog mix of reports with a file (2025-11 to 2026-10). Full output, with per-format recall and its intervals: `artifacts/metrics/title-image-fusion-1.0.0_metrics.json`.

| Split | Reports | Weighted accuracy | Weighted macro-F1 |
|---|---|---|---|
| val (2026-04 to 2026-06) | 1,855 | 0.733 | 0.659 |
| test (from 2026-07) | 2,732 | 0.735 [0.717, 0.754] | 0.647 [0.601, 0.682] |

Across three balanced seeds the same recipe gives test accuracy 0.727 and macro-F1 0.634 (`artifacts/metrics/title-image-fusion_variants.json`, which also has the ablations: without the image 0.637, without the title 0.583, without prior correction 0.705).

Read these numbers with care:

- **Test is not a clean holdout any more.** It was used for every comparison in [docs/experiments.md](docs/experiments.md). Build a fresh holdout before quoting a final number.
- **Rare formats are weak.** On test, recall is 0.46 for Assessment, 0.25 for Evaluation and Lessons Learned and 0.42 for Appeal (12 reports). There are no UN Document reports in test, and 3 in val. Use the intervals in the metrics file.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[export,dev]"
```

`export` adds onnx, onnxruntime and onnxscript (needed for `rwcf-export` and for running the bundle). `dev` adds pytest.

Environment variables:

- `RELIEFWEB_API_APPNAME` (required for the fetch commands) and `RELIEFWEB_API_URL`: put them in `.env` (see `.env.example`).
- `RWCF_DATA_DIR` (optional): where `data/` lives. Default: `data/` in the repo.
- `HF_HUB_OFFLINE=1` (optional): use cached Hugging Face weights when the network is blocked. The first run needs network access for the blink encoder and the stock MobileNetV4 weights.

## Data

All training data is built by this repo into `data/` (git-ignored):

```
data/catalog.csv                          every report with a title and a format      rwcf-fetch-catalog
data/exports/report-final-classify-corpus-*.jsonl
                                          classified reports (pre-edit and final)     drupal/ script
data/api_fields.jsonl                     API metadata of the reports used            rwcf-fetch-previews
data/images/<source>/<id>.png             preview images                              rwcf-fetch-previews
data/image-corpus.csv                     one row per report with an image            rwcf-build-corpus
data/training_table.csv                   corpus plus splits                          rwcf-build-dataset
```

Steps, in order:

1. **Classified export.** `drupal/export-report-final-classify-corpus.php` runs on the ReliefWeb Drupal site with `drush php:script` (usage in its header). It writes one JSON line per report that went through auto-classification, with the `classify_*` fields (title, file flag and page count the classifier saw) and the `final_*` fields (as published). Copy the file to `data/exports/`. The API does not keep the `classify_*` fields, so this step cannot be replaced.
2. `rwcf-fetch-catalog` crawls the API (about a thousand calls, resumable) into `data/catalog.csv`. It gives the prior and the pool the image sample is drawn from.
3. `rwcf-fetch-previews` downloads API previews: every classified report (`images/api_classified/`) and, per format, a sample of the catalog spread over source and year (`images/api_catalog/`, `--per-format 3000` by default). It also keeps the API metadata in `data/api_fields.jsonl`. Everything is resumable. `--replace-renders` also fetches the API preview of reports that only have a locally rendered one (`images/pdf_render/`, older data that this repo cannot recreate). Try it small first: `rwcf-fetch-previews --skip-classified --per-format 50`.
4. `rwcf-build-corpus` merges images, API metadata, export and catalog into `data/image-corpus.csv` (image paths relative to `data/`). A report with both an API and a rendered preview uses the API one.

Fetching new previews changes the training mix, so a model trained on a fresh download is a new MINOR version (see Versioning). The 1.0.0 numbers come from the data the repo was first built with: 13,108 classified API previews, 17,590 catalog API previews and 27,654 PDF renders.

## Train and export

```bash
rwcf-build-dataset        # splits and training table (data/training_table.csv), after the Data steps
rwcf-extract-features     # frozen MobileNetV4 features for every row, about 30 minutes on CPU
rwcf-train                # fit on train, score val and test, write the metrics file
rwcf-export               # fit again, write the inference bundle, check parity, write golden cases
pytest                    # tests, including the bundle's golden cases once it is exported
```

`rwcf-prior` rewrites `artifacts/metrics/format_prior_recent.json` (a record of the prior; training reads the catalog directly). The prior window and the other training settings are in `src/rw_content_format_classifier/config.py`.

## Inference bundle

`rwcf-export` writes `artifacts/infer/title-image-fusion/`, which is tracked in git:

| File | Content |
|---|---|
| `backbone.onnx` | MobileNetV4-small without its classifier. Input `input` (1, 3, 224, 224) float32, output `features` (1, 1280). |
| `head.npz` | PCA, scaler, logistic regression, training mix and prior, as numpy arrays. |
| `meta.json` | Name, version, class order, preprocessing, page bins, encoder id and pinned revision, training settings, metrics summary, parity results. |
| `golden.json` | Seven reports (title, page count, small JPEG) with the probabilities the bundle must reproduce. |

How a report is scored (`src/rw_content_format_classifier/infer.py` is the reference implementation):

1. Title: `StaticModel.encode([title], max_length=None)` on the pinned blink revision, giving 256 values.
2. Pages: 9 values. Page count `null` sets "missing"; otherwise one range bin (below 2 counts as the first bin) and `(log1p(pages) - mean) / std`.
3. Image: convert to RGB, letterbox to 224 x 224 with **white** padding (bilinear), scale to 0-1, ImageNet normalization, run the backbone.
4. PCA to 64, concatenate `[title, pages, pca]` (329 values), standardize, softmax regression, multiply by `prior_ratio` (catalog share / training share) and renormalize.

Parity checks run on every export and fail it if broken: the numpy head must match scikit-learn on all population rows to 1e-4, and the full path from image file to probabilities must match on 300 val and test reports to 1e-4 (measured: 4e-6, same label on every report).

```python
from PIL import Image
from rw_content_format_classifier import infer

bundle = infer.load_bundle()                      # artifacts/infer/title-image-fusion
infer.classify(bundle, "Syria: Situation Report No. 12", Image.open("thumb.png"), pagecount=8)
```

## Versioning

`MODEL_NAME` and `MODEL_VERSION` are in `config.py`. They name the bundle, the metrics file (`title-image-fusion-<version>_metrics.json`) and the `model` field the service returns. Bump the version when the model changes:

- **MAJOR**: the recipe changes (inputs, encoders, preprocessing, classifier).
- **MINOR**: the same recipe retrained on newer data or with a refreshed prior.
- **PATCH**: a packaging or export fix that does not change predictions.

`meta.json` records the training cutoff, prior window, library versions and git state, so two bundles can be compared. The released history is the git history of `artifacts/infer/`.

## Layout

```
pyproject.toml, LICENSE, README.md
drupal/             export script for the classified reports (run on the ReliefWeb site)
src/rw_content_format_classifier/
  config.py         paths, class order, splits, preprocessing, model name and version
  reliefweb.py      small API client (paging by id, downloads)
  catalog.py        catalog crawl (rwcf-fetch-catalog)
  previews.py       preview download and API metadata snapshot (rwcf-fetch-previews)
  classified_export.py  reader for the Drupal export
  corpus.py         image corpus table (rwcf-build-corpus)
  data.py           corpus, splits, training table (rwcf-build-dataset)
  images.py         RGB loading and letterboxing
  features.py       frozen MobileNetV4 features, chunked cache (rwcf-extract-features)
  text.py           title corruption, title inputs, cached blink embeddings
  side_features.py  page-count bins and other side features, fit on training rows
  prior.py          catalog prior for reports with a file (rwcf-prior)
  table.py          training table and cached features and embeddings
  model.py          the recipe: balanced sampling, fit, prior correction, weighted metrics
  train.py          fit and score the released model (rwcf-train)
  export.py         inference bundle and parity checks (rwcf-export)
  infer.py          reference inference from the bundle (numpy, onnxruntime, model2vec)
tests/              splits, recipe helpers, inference and golden cases
experiments/        side studies and history, not part of the model (see docs/experiments.md)
docs/experiments.md how the model was reached and what was tried
artifacts/infer/    tracked inference bundle
artifacts/metrics/  tracked metrics
data/               git-ignored (catalog, export, images, training table, embeddings, features)
```

For the history of the model (data and splits, the renderer check, the ablation ladder, what was tried and dropped, the blind label review and the no-file exploration), see [docs/experiments.md](docs/experiments.md).
