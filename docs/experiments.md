# Experiments and history

How the title-image-fusion model (called "v1" below) was reached, and the side studies around it. The model itself, how to train and export it, and the numbers for the released version are in the [README](../README.md).

**Where the code is.** Everything here that is not part of the model lives in `experiments/`: modules in `experiments/rwcf_experiments/`, scripts in `experiments/scripts/`, tests in `experiments/tests/`. Run them from the repo root with the package on the path:

```bash
PYTHONPATH=src:experiments python experiments/scripts/<script>.py        # most scripts
PYTHONPATH=src:experiments python -m rwcf_experiments.g0                 # Gate G0
PYTHONPATH=src:experiments python -m rwcf_experiments.ablate             # Stage B ladder
pytest experiments/tests                                                 # tests of the experiment code
```

Comparisons with two earlier models (a title-only model and an image-only model, both trained outside this repo) and a fine-tuning experiment were run once. Their scripts were removed because they depend on those models. The results stay below and in `artifacts/metrics/`.

**Status of each line of work.**

- Stage A (data and splits), Gate G0 (renders vs API previews), Stage B (frozen-feature ladder): done, kept as the basis of the model.
- Simple model v1: released as title-image-fusion 1.0.0.
- Tried and not adopted: source information (source table, source ID), training on classified rows only, fine-tuning the image branch, late fusion, more image and title dimensions, potion titles, aspect ratio.
- Second model for reports without a file: exploratory, not used. Reports without a file are handled by heuristics in `rwint9-site-lite` (default News and Press Release unless the source history says otherwise); about 97% of them are News.

---

## Stage A: data and splits

Splits (parameters in `config.py`):

| Split | Rows | Rule |
|---|---|---|
| train | 52,341 | every row created before 2026-04-01 (classified, catalog and renders) |
| val | 1,918 | classified rows with an API preview, 2026-04-01 to 2026-06-30 |
| test | 2,828 | classified rows with an API preview, from 2026-07-01 |
| excluded | 1,265 | rows after the cutoff that are not production-like (for example renders of classified reports) |

- Val and test contain only API previews (checked by `validate_splits`).
- Test is small for rare formats: UN Document 5, Appeal 12, Evaluation and Lessons Learned 29. Use the bootstrap intervals.
- Sample weights, used by some experiments (the released model trains on a balanced sample and ignores them): classified rows 1.0, catalog and render rows 0.4.
- Images: 13,108 API previews of classified reports, 17,590 API previews sampled from the catalog, and 27,654 renders made locally from PDFs. The repo has no renderer. `rwcf-fetch-previews --replace-renders` fetches the API preview for those reports instead (see the README, Data).

---

## Gate G0: API previews vs PDF renders

Paired reports (both an API preview and a render): 2,079.

| Check | Result |
|---|---|
| Width | 700 px in every image, both sources |
| Height | 99.95% within 2 px. 354 renders are 1 px shorter. One pair differs by 703 px (an xlsx attachment) |
| Pixels, same-size pairs (1,697) | median MAE 0.04 (0–255 scale), median 97% identical pixels |
| Pixels, visibly different (MAE > 1) | **20% of pairs**. Map **42%**, Evaluation 25%, Infographic 22%, Situation Report 3% |
| Page and rotation cases (5 paired) | 2 page-2 pairs identical; a rotated pair (MAE 2.1) and a page-2 pair (MAE 4.0) close but not exact; a page-3 pair differs by 1 px |
| PNG mode (raw files) | API previews are never plain RGB; 16% of renders are. Mode alone finds only 16% of renders |
| Source probe, frozen MobileNetV4 (grouped by report) | accuracy **0.501**, AUC 0.499 (chance) |
| Source probe, colour statistics | accuracy **0.503**, AUC 0.505 (chance) |

The sources can't be told apart in aggregate, and the raw PNG mode is removed by converting to RGB before any features (`images.load_rgb`). But about one fifth of the pairs differ visibly, mostly as colour on Maps. A model trained on renders could learn a slightly different Map colour distribution than production sees.

**Decision (2026-11-27): accept the shift.** Renders stay in training. Map results are reported on API previews only. Val and test are already API-only, so no data change was needed. Revisit if Map recall on API previews is poor, or if the renderer changes.

---

## Stage B: frozen-feature ablation ladder

Same rows and splits throughout. Image features are frozen MobileNetV4 (stock ImageNet weights, letterboxed to 224 with white fill, PCA fit on training rows). Title embeddings are frozen blink (`minishlab/blink-multilingual-64M-int8`) unless marked. Side features are fit on training rows only: has-file, page-count bins (none, missing, 1, 2, 3-4, 5-9, 10-19, 20-49, 50+), log pages, aspect ratio, and a one-hot source with a minimum count of 5 plus an `UNK` bucket. Logistic regression or MLP (512, 128) with sample weights (classified 1.0, others 0.4). Full table: `artifacts/metrics/stage_b_ablation.json`.

**Clean** means the 276 test rows that an earlier title-only model (trained outside this repo) never trained on. That model was trained on most of the other test rows (see Pitfalls), so its numbers on the full test set are not valid comparisons. The code no longer computes the clean subset, because it needed that model's split.

| Variant | Test macro-F1 (95% CI) | Test acc | Clean macro-F1 | Clean acc |
|---|---|---|---|---|
| B2: earlier title-only model (potion, MLP) | 0.789 (contaminated) | 0.889 | **0.652** | **0.812** |
| L1: title only (logreg) | 0.481 [0.43, 0.52] | 0.636 | 0.470 | 0.652 |
| L2: + file / page count | 0.535 | 0.687 | 0.547 | 0.677 |
| L3: + source | 0.589 | 0.710 | 0.568 | 0.699 |
| L4: + aspect (all side features) | 0.595 [0.54, 0.63] | 0.711 | 0.582 | 0.703 |
| L5: + image PCA 32 | 0.654 | 0.757 | 0.617 | 0.754 |
| L6: + image PCA 64 | 0.669 [0.64, 0.69] | 0.759 | 0.644 | 0.764 |
| G1: gradient boosting, same inputs as L6 | 0.698 [0.66, 0.73] | 0.781 | 0.662 | 0.783 |
| M: MLP blink + side + image 64 (**candidate**) | **0.684** [0.65, 0.71] | 0.781 | **0.671** | 0.793 |
| M: same without title corruption | 0.682 | 0.775 | 0.683 | 0.793 |
| M: MLP potion + side + image 64 | 0.675 | 0.759 | 0.635 | 0.790 |

Arms and checks:

- **Image features matter most for Map and Infographic.** Adding the image (L4 → L6) raises the Map recall from 0.60 to 0.90, and Map precision from 0.44 to 0.69 (3-class view, test). Frozen image features alone (with side features, no title) reach 0.52 test macro-F1.
- **Potion vs blink:** no clear difference. Potion is ahead on val (0.680 vs 0.667 for the linear model) but behind on test and clean.
- **Title corruption:** no clear difference. For the linear model, no corruption is slightly ahead on val (0.679 vs 0.667) and test (0.675 vs 0.669). For the MLP, corruption is ahead on val (0.675 vs 0.664) and behind on clean (0.671 vs 0.683), and tied on test. Kept on.
- **Final title instead of pre-edit:** scoring the same model on the final title gives 0.688 test macro-F1, above the pre-edit 0.669. So there's no measurable cost of the pre-edit title in this ladder. Final titles can contain the label (editors add format words), so this is not an upper bound.
- **Gradient boosting** is only about 3 points above the MLP, so the frozen inputs are near their ceiling. Further gains need better inputs (a fine-tuned image tower, or the body text), not just a bigger head.
- **Comparison with the earlier title-only model:** on the 276 clean test rows, the candidate scores 0.671 macro-F1 and 0.793 accuracy. The earlier model scores 0.652 and 0.812. This is within noise for 276 rows (about ±5 points).

What this supports, and what it doesn't:

- The ladder shows that the image adds about 7 points of macro-F1, almost all in Map and Infographic.
- The candidate is comparable to the earlier title-only model on clean rows. It is not clearly better.
- Choices that rest on differences of 1–2 points (corruption, potion vs blink) are not settled. They need bootstrap intervals or repeated seeds to be decided.

---

## Simple model v1 (title-image-fusion) and experiments (2026-11-27)

**Population:** reports with a file and a thumbnail (the 345 rows without a file are excluded). `has_file` is not a feature, since it is 1 for every row.

**v1:** one logistic regression (C = 1, standardized inputs) on blink title, page-count bins, log pages and frozen image PCA 64. The aspect ratio was dropped: on validation it moved 47 predictions, helped 20, hurt 19 (editor agreement 75.2% with, 75.1% without; `artifacts/metrics/aspect_direction.json`). Training uses a balanced sample of at most 3,000 reports per format from the train split. The probabilities are then multiplied by (catalog prior / training sample share) and renormalised. The catalog prior is reports with a file created 2025-11 to 2026-10.

Protocol for the experiments: val decides, using catalog-weighted log loss. Test is reported once after the decision. Metrics are weighted to the catalog mix. Seeds 0–2 unless noted.

**Comparisons on the same rows** (3-class view: Map, Infographic, Other; 4,503 val and test rows, common to all models):

| Model | 3-class acc |
|---|---|
| v1 (ours, balanced + correction, with aspect ratio; not rerun without it) | **0.916** |
| Earlier title-only model, refit on our train split (+ correction) | 0.892 |
| Earlier image-only model, refit on our train split (+ correction) | 0.889 |
| Text only (v1 without image, with aspect ratio; not rerun) | 0.840 |
| Earlier image-only model as shipped (+ correction) | 0.810 |

The earlier title-only model shipped with this data in its training set: its shipped test score is contaminated (see Pitfalls), so only the refit version is a fair comparison.

**Experiments (11 formats, test; means over seeds unless noted):**

| Experiment | Result | Decision |
|---|---|---|
| v1 baseline (3 seeds, no aspect ratio) | test acc 0.727, macro-F1 0.634 (val acc 0.721) | kept |
| v1 with aspect ratio (previous baseline, 3 seeds) | test acc 0.724, macro-F1 0.625 (val acc 0.723) | dropped, aspect ratio gave no measurable gain |
| v1 with potion-multilingual-128M titles instead of blink (3 seeds, `experiments/scripts/v1_title_encoder.py`) | val acc 0.711 vs 0.721 (paired diff −1.0 pt, mean of seeds); test −2.0 pt (CIs exclude 0 for all seeds, test contaminated); clean −0.6 pt; macro-F1 val 0.612 vs 0.637, test 0.577 vs 0.634 (potion is fp32, 512 MB in memory; blink is int8, 64 MB) | kept blink; potion is not better |
| 1. Source table, 1-year half-life (point-in-time, shrunk toward the global mix) | val log loss −0.03 in all seeds, but test log loss +0.02 and test acc −1.2 pp (CI −2.3 to −0.2, seed 0) | not adopted |
| 1. Source table, no decay | test log loss +0.01, acc flat | not adopted |
| 1. Source ID one-hot | test log loss +0.07, acc flat | not adopted |
| 2. Classified rows only (8.2k) | val acc 0.722, test 0.672 | not adopted |
| 2. Pool rows only (31.7k, corrupted titles) | val acc 0.656, test 0.666 | not adopted |
| 2. Both, size-matched to classified counts | val acc 0.675, test 0.672 | not adopted |
| 3. Fine-tuned MobileNetV4 + tabular branch (1 seed, 8 epochs, no selection) | val acc 0.778 (v1: 0.734), but test acc 0.737 (v1: 0.734, CI −1.6 to +2.1); test log loss 0.91 vs 0.79 (overconfident) | not adopted |

What these show:

- **Training data:** both sources are needed. Classified rows carry most of the accuracy. The pool adds volume and rare-format coverage (classified has only 9 UN Document and 65 Appeal rows). Keep the v1 mix.
- **Source information:** the source table improves val log loss but not test. Val and test contain almost only sources that already have history (about 99.96% of rows), so they barely test unseen sources, which is where a source feature should help. Testing that needs a source-held-out split.
- **Fine-tuning:** the val gain did not hold on test. Calibration is poor, so log loss is worse on both splits. More seeds and calibration on val would be needed before this could be trusted.
- **Earlier results:** late fusion gives no gain over the joint model (3-class test acc 0.910 vs 0.909). More image dimensions (PCA 128–256) and a larger MLP head move accuracy by under 1 pp, within noise. 1,280 image dimensions hurt.

**Test is no longer a clean holdout.** It has been used for every comparison above. Before any final number is reported, build a fresh holdout (for example newer classified reports, frozen until reporting) or a source-held-out split.

Scripts and outputs (the baseline comparison, late fusion and fine-tuning scripts were removed with the earlier models they needed; their outputs `baseline_comparison.json`, `late_fusion.json`, `experiment_finetune.json` and `visual_style_train_history.json` stay in `artifacts/metrics/`):

- `experiments/scripts/dimension_sweep.py`, `experiments/scripts/mlp_followup.py`: dimension and head checks.
- `experiments/scripts/build_source_table.py`, `experiments/scripts/experiment_source_table.py`, `experiments/scripts/experiment_training_data.py`: Experiments 1 and 2 (`artifacts/metrics/experiment_*.json`).
- `src/rw_content_format_classifier/model.py` (recipe), `experiments/scripts/v1_variants.py` (variants table, `artifacts/metrics/title-image-fusion_variants.json`).
- `experiments/rwcf_experiments/source_table.py`: point-in-time source features. Tests in `experiments/tests/test_source_table.py` check that only earlier reports from the same source are used.

### Blind label review (val + test)

One blind review compared the editor's final format, v1, a text-only model and the earlier image-only model on the 4,503 common val and test classified reports, using three strata weighted back to 4,503 (all 1,487 three-class disagreements, 400 of 580 format disagreements, 300 of 2,436 full agreements; 2,187 cards). A reviewer picked one of the 11 formats per card from the thumbnail, the pre-edit title and the page count. The results are in `artifacts/metrics/review_results.json`. The review scripts were removed because they need the earlier image-only model's predictions.

---

## Second model: reports without a file (title, body, body length)

Reports without an attachment have no thumbnail or page count, so v1 does not apply. Inputs here are the title, the body (markdown) and the body length. The population is reports with no `file`, importer-submitted and editor-created alike.

**The task is very skewed.** In the last 12 months of the catalog, 97.3% of no-file reports are News and Press Release (Analysis 1.4%, Situation Report 0.9%, everything else under 0.2%). Always predicting News gets about 97% accuracy, so accuracy is not reported as a headline. The metrics are average precision (AP) of "not News" (score = 1 − P(News)), AP of Analysis and of Situation Report, and log loss. Map, Infographic and UN Document are essentially absent without a file.

**Data** (`data/nofile/`, git-ignored). Reports dated from 2025-07-01 come from the editor corpus (it covers about all no-file reports from then on), with the pre-edit title and body where a snapshot exists (about 40% of rows). Older reports (2016 to 2025-06) come from the API, fetched by id with a "no file" condition: every non-News report plus 700 News per year, sampled with a fixed seed from the catalog ids. 21,527 reports in total (11,835 API, 9,692 corpus). Bodies are markdown, cleaned to plain text (`body_text.clean_markdown`), first 512 words. Titles of training rows without a pre-edit title are corrupted as in v1.

**Model and evaluation.** The v1 recipe (blink embeddings, balanced sample of at most 3,000 per format, standardized logistic regression, prior correction) with the body length as a side feature (7 bins plus log1p words, like the page count). Evaluation uses five forward-chaining folds (quarters from 2025-07; F4 and F5 are the v1 val and test periods): each fold trains on everything dated before it and is scored on the corpus reports inside it, with the prior taken from the 12 months before the fold. Seeds 0–2.

**Comparison at C = 1** (pooled folds, 9,692 reports, 253 not News):

| Arm | AP not News | AP Analysis | AP Situation Report | Log loss |
|---|---|---|---|---|
| Prior only | 0.028 | 0.015 | 0.011 | 0.154 |
| Body length only | 0.065 | 0.024 | 0.010 | 0.154 |
| Title | 0.134 | 0.132 | 0.068 | 0.158 |
| Title + length | 0.177 | 0.152 | 0.065 | 0.154 |
| Title + body (1 embedding) + length | **0.234** | **0.278** | 0.041 | 0.148 |
| Title + body (2 embeddings) + length | 0.207 | 0.252 | 0.065 | 0.211 |

At C = 1 the two-embedding arm looked worse than the one-embedding arm, mainly in log loss. That was a regularisation artefact: it has twice the input dimensions, and every arm improves with stronger regularisation (`experiments/scripts/nofile_regularisation_check.py`). The fair comparison picks C per arm on the early folds (F1–F3) and scores it on the late folds (F4–F5; 3,803 reports, 99 not News):

| Arm (chosen C) | AP not News | AP Analysis | AP Situation Report | Log loss |
|---|---|---|---|---|
| Title + length (0.1) | 0.130 | 0.085 | 0.086 | 0.161 |
| Title + body (1 embedding) + length (0.003) | 0.140 | 0.168 | 0.038 | 0.144 |
| Title + body (2 embeddings) + length (0.001) | **0.177** | **0.178** | **0.233** | **0.138** |

Paired differences on the late folds (95% row-bootstrap interval):

- Two embeddings minus title + length: AP not News +0.047 [+0.001, +0.100], Analysis +0.093 [+0.040, +0.187], Situation Report +0.147 [+0.072, +0.219].
- Two embeddings minus one embedding: AP not News +0.036 [+0.012, +0.070], Situation Report +0.195 [+0.089, +0.314], Analysis +0.010 [−0.026, +0.055] (no difference).
- One embedding minus title + length: Analysis +0.083 [+0.027, +0.166], not News +0.011 [−0.042, +0.067].

**What this says** (on average precision and log loss; accuracy and macro-F1 were not computed for this task, because always predicting News already scores about 97% accuracy). The body adds clear signal for Analysis. Keeping the title and body as separate embeddings also helps Situation Report, which one mixed embedding dilutes. The body length helps the title model (not News AP 0.134 → 0.177 at C = 1, interval excludes 0).

**Caveats.**
- Only 253 reports are not News across the five folds, and 99 in the late folds, so intervals are wide. Other rare formats (Other, Assessment, Manual, Evaluation, Appeal, UN Document) have too few evaluation reports to score.
- At the corrected argmax nearly every arm predicts News almost always; a decision threshold is still to be chosen.
- On the reports with a pre-edit title and body (4,757 rows, 103 not News) every arm is close to the prior at C = 1 (not News AP 0.05 against a 0.03 base rate; checked at C = 1 only). This suggests the pooled numbers are carried mostly by reports without a snapshot, whose titles are final, but I have not split the pooled score by group. How the service sees the two groups is to be confirmed.
- C was chosen on F1–F3 and the grid stops at 0.001. At the edge the two-embedding arm is flat on not News AP and log loss but still rising on Situation Report AP (0.165 at C = 0.003, 0.178 at 0.001).

Scripts: `experiments/scripts/fetch_nofile_bodies.py` (API fetch, resume-safe), `experiments/scripts/build_nofile_table.py`, `experiments/scripts/experiment_nofile_body.py` (`artifacts/metrics/nofile_body_comparison.json`), `experiments/scripts/nofile_regularisation_check.py` (`artifacts/metrics/nofile_regularisation_check.json`). Tests: `experiments/tests/test_nofile.py`.

**Within-source patterns (exploratory).** `experiments/scripts/within_source_patterns.py` compares non-News and News reports inside the same source, on title, body and language, for the top non-News sources in the editor-revised corpus (`artifacts/metrics/within_source_patterns.json`). No within-source difference survives the multiple-comparison correction (Benjamini-Hochberg, q < 0.05 across 200 tests). The main limit is sample size: the largest non-News sources have almost no News in the same window (USIP 208 non-News against 7 News; ACLED 32 against 3; SPARC and FEWS NET none), and the sources with many News have only 7 to 17 non-News reports. Pooled cues (headings, bullets, colons and years in titles lean non-News; bold, long bodies, quotes and "for more information" lean News) do not agree across sources, and the distinctive title words are publisher or topic words (for example "peace" and "myanmar" for USIP). The source itself is the strongest signal. A within-source test needs News baselines for the same publishers from the full history.

---

## Pitfalls

- **The earlier title-only model had seen most of the test rows.** 2,260 of the 2,828 test rows were in its training split. Its test score on the full set (0.889 accuracy) is 8 points above its score on the 276 rows it never trained on (0.812). Only the clean subset is a fair comparison with it. Our own models never train on test rows, so they are unaffected.
- **The title corruption is a proxy.** The edit shares come from the real pairs (suffixes, word changes, case, truncation), but rewrites (about 78% of edits) aren't simulated, and the operation probabilities are not fit. It is applied once per row (fixed seed), so training sees one corrupted copy.
- **The MLP's early stopping uses a random 10% of training rows.** Recurring series can leak into that check, so the MLP numbers on val may be slightly optimistic. The test rows are not affected.
- **Source one-hot is wide** (761 sources with at least 5 training rows). It is the linear form of a 32-dimensional source embedding. An embedding or a hashed encoding is untested.
- **Do not use `image_source` or the PNG mode as a feature.** Both identify the source.
- **Do not train classified rows on the final title.** About 66% of classified titles are edited after classification.
- **Do not put PDF renders in val or test.** `validate_splits` fails the build if it finds any.
- **Letterboxing hides aspect, but the aspect ratio does not help.** It is dropped from the model (see Simple model v1). `image_aspect` stays in the data, and the `aspect` block is still used by the older experiment scripts.
- **Thresholds in `experiments/rwcf_experiments/g0.py`** (0.60 probe accuracy, MAE 1.0, 10% visibly different) were set after the first look at the data. They are reporting conventions, not a pre-registered test.
