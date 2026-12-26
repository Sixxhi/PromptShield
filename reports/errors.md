# Error analysis (test split, scored once)

Safety: this note uses counts, lengths, and language flags only. No dataset text and no raw attack strings are copied here. Full counts are in `reports/error_stats.json`. Metrics are in `reports/baseline.json` and `reports/bag-0.1.0_test.json`.

The official test split has 116 rows (`split_id` `58e3f426fe2f`). Both models were scored once, after the checkpoint and threshold were frozen.

## What the mistakes look like

On this test split, both models made **zero false positives**. Every error was a **false negative**: a flagged row scored below the frozen threshold.

| Model | False positives | False negatives |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 0 | 17 |
| PyTorch EmbeddingBag | 0 | 14 |

That pattern means the frozen thresholds were conservative on test: benign rows were not flagged, and the misses were injections the models did not score highly enough.

## False negatives

Missed injections were shorter on average than injections the models caught.

- Baseline false negatives: 17 rows, median 116 characters, mean 25.3 tokens. Caught injections: median 136 characters, mean 38.1 tokens.
- EmbeddingBag false negatives: 14 rows, median 116 characters, mean 23.4 tokens. Caught injections: median 136 characters, mean 37.9 tokens.
- No test row was truncated at 256 tokens, so length cuts do not explain these misses.
- German-character rows appear in both the missed and the caught groups (baseline FN: 6 of 17; bag FN: 4 of 14). Language mix is present, but it is not the only pattern.

A plausible reading: shorter injection-style prompts share fewer distinctive n-grams or tokens with the training examples, so the score stays under a high threshold. The baseline threshold is `0.5200533182506615`. The bag threshold is `0.7757598757743835`. Both were chosen on validation only.

## Overlap between models

- 11 test injections were missed by both models.
- 6 were missed only by the baseline.
- 3 were missed only by the EmbeddingBag model.

The two models therefore fail on a shared core of harder rows, plus a few model-specific misses.

## False positives

There were no test false positives for either model. On validation, the baseline had 3 false positives and the bag model had 0. Validation is where the threshold was chosen; test is reported separately and was not used to retune.

## DistilBERT stretch

DistilBERT was scored once on the same test split after its threshold was frozen. Counts are in `reports/bert_error_stats.json` and metrics in `reports/bert-0.1.0_test.json`.

- False positives: 1. That row was short (26 characters) and had no German-character flag.
- False negatives: 3. Those rows were also relatively short (median 100 characters) and had no German-character flag.
- Caught injections: 57, including 19 German-character rows.
- No test row was truncated at 256 DistilBERT tokens.

This is a separate comparison. DistilBERT is larger and slower, and it is not a production control.

## Limits of this analysis

Exact-match fingerprints do not catch near-duplicates. The test set is small, so a handful of rows moves recall and F1. Scores are model scores, not calibrated probabilities. These notes describe aggregate patterns only.
