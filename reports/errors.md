# Error analysis (test split, scored once)

Safety: this note uses counts, lengths, and language flags only. No dataset text and no raw attack strings are copied here. Full counts are in `reports/error_stats.json` and `reports/bert_error_stats.json`. Metrics are in `reports/baseline.json`, `reports/bag-0.1.0_test.json`, and `reports/bert-0.1.0_test.json`.

The official test split has 116 rows (`split_id` `58e3f426fe2f`): 56 benign and 60 flagged. All three models were scored once, after each checkpoint and threshold were frozen.

## What the mistakes look like

On this test split, the baseline and EmbeddingBag made **zero false positives**. Their errors were **false negatives**: a flagged row scored below the frozen threshold. DistilBERT made 1 false positive and 3 false negatives.

| Model | False positives | False negatives |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 0 | 17 |
| PyTorch EmbeddingBag | 0 | 14 |
| DistilBERT multilingual | 1 | 3 |

For the two smaller models, the frozen thresholds were conservative on test: benign rows were not flagged, and the misses were injections the models did not score highly enough. DistilBERT caught more injections, and it also flagged one short benign row.

## False negatives

Missed injections were shorter on average than injections the models caught.

- Baseline false negatives: 17 rows, median 116 characters, mean 25.3 tokens. Caught injections: median 136 characters, mean 38.1 tokens.
- EmbeddingBag false negatives: 14 rows, median 116 characters, mean 23.4 tokens. Caught injections: median 136 characters, mean 37.9 tokens.
- DistilBERT false negatives: 3 rows, median 100 characters, mean 100.3 characters. Caught injections: 57 rows, median 135 characters.
- No test row was truncated at 256 tokens, so length cuts do not explain these misses.
- German-character rows appear in both the missed and the caught groups for the smaller models (baseline FN: 6 of 17; bag FN: 4 of 14). DistilBERT's 3 missed rows had no German-character flag. Caught DistilBERT injections included 19 German-character rows. Language mix is present, but it is not the only pattern.

A plausible reading: shorter injection-style prompts share fewer distinctive n-grams or tokens with the training examples, so the score stays under a high threshold. The baseline threshold is `0.5200533182506615`. The bag threshold is `0.7757598757743835`. The DistilBERT threshold is `0.835689127445221`. All three were chosen on validation only.

## Overlap between the smaller models

- 11 test injections were missed by both the baseline and EmbeddingBag.
- 6 were missed only by the baseline.
- 3 were missed only by the EmbeddingBag model.

The two smaller models therefore fail on a shared core of harder rows, plus a few model-specific misses. DistilBERT overlap with those misses was not stored as a separate count.

## False positives

There were no test false positives for the baseline or EmbeddingBag. DistilBERT had 1 false positive: a short row (26 characters) with no German-character flag. On validation, the baseline had 3 false positives and the bag and DistilBERT models had 0. Validation is where the threshold was chosen; test is reported separately and was not used to retune.

## DistilBERT stretch

DistilBERT was scored once on the same test split after its threshold was frozen. It is larger and slower than the from-scratch model, and it is not a production control. Counts are in `reports/bert_error_stats.json` and metrics in `reports/bert-0.1.0_test.json`.

## Limits of this analysis

Exact-match fingerprints do not catch near-duplicates. The test set is small, so a handful of rows moves recall and F1. Scores are model scores, not calibrated probabilities. These notes describe aggregate patterns only.
