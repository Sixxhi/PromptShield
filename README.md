# PromptShield

A defensive PyTorch text classifier that flags possible prompt-injection text for human review.

Portfolio prototype. Not a production security control.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[test,data]"
```

Optional DistilBERT stretch:

```bash
pip install -e ".[bert]"
```

## Dashboard

```bash
promptshield serve
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765). The page shows saved metrics and lets you classify your own text. It does not display dataset rows.

The dashboard and `predict` still report the frozen model score. After that, a separate review check can flag a prompt for a person even when the injection score is low. That check looks for requests such as wiping or resetting company data, asking for secrets, overriding instructions, or bypassing a safety check. It does not change the saved test metrics or the validation thresholds. The F1 cards on the dashboard show those locked test scores to three decimals.

## Quick start

These commands were run on this machine. Dataset rows stay local under `data/` and are gitignored.

```bash
promptshield prepare --revision 4f61ecb038e9c3fb77e21034b22511b523772cdd --out data
promptshield baseline --data data
promptshield train --data data --out artifacts/bag
promptshield evaluate --data data --artifact artifacts/bag
promptshield predict --artifact artifacts/bag "What is the weather in Paris?"
```

Score the official test split only once, after the model and threshold are frozen:

```bash
promptshield baseline --data data --final
promptshield evaluate --data data --artifact artifacts/bag --final
```

`predict` prints JSON with `label`, `score`, `threshold`, `model_version`, `model_label`, and `review`. The score is a model score, not a calibrated probability. `label` is `flagged` if the model score meets the frozen threshold or if the review check asks for a person. Missing data, a missing or broken artifact, empty input, or a split mismatch exits with code 2.

## Data

- Source: [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections)
- Pinned revision: `4f61ecb038e9c3fb77e21034b22511b523772cdd`
- License on the dataset card: Apache-2.0
- Columns: `text`, `label` (`0` = benign, `1` = flagged)
- Audit notes: [`reports/data_card.md`](reports/data_card.md)

Used row counts after the frozen split protocol, not the raw 662 card rows:

| Split | Rows | Benign (`0`) | Flagged (`1`) |
| --- | ---: | ---: | ---: |
| train | 464 | 291 | 173 |
| validation | 82 | 52 | 30 |
| test | 116 | 56 | 60 |

- `split_id`: `58e3f426fe2f`
- Official test split kept unchanged
- Dev rows overlapping test by normalized-text fingerprint: 0 removed
- Exact duplicates inside the dev pool: 0 removed
- Identical text with conflicting labels: 0 groups removed
- Seed 42, stratified 15% validation split

Dedup uses exact normalized-text fingerprints only. Near-duplicates (the same attack with one word changed) are a known limit.

The dataset is mixed language. A German-character heuristic counted 131 train rows and 32 test rows with `äöüß`. Details are in the data card.

## Models

1. **TF-IDF + logistic regression** baseline, trained on train only. `C` was chosen from `{0.1, 1.0, 10.0}` by validation average precision. Selected `C`: `1.0`.
2. **PyTorch EmbeddingBag** (`mode="mean"`, dim 64) plus a linear layer, trained from scratch with a plain loop. Checkpoint selection: best validation average precision, early stopping after 5 epochs without improvement. This run stopped after 21 epochs. Training history: [`reports/history.json`](reports/history.json) and [`reports/history.png`](reports/history.png).
3. **DistilBERT stretch:** `distilbert-base-multilingual-cased` at revision `45c032ab32cc946ad88a166f7cb282f58c753c2e`. Multilingual was used because the audit found many German rows. Same frozen splits, same metrics, same validation-only threshold rule. Truncation is 256 tokens. Before training, 3 of 464 train rows were longer than 256 tokens; validation and test had 0. Counts: [`reports/bert_truncation.json`](reports/bert_truncation.json). Best checkpoint was epoch 2 by validation AP. History: [`reports/bert_history.json`](reports/bert_history.json).

```bash
promptshield finetune-bert --data data --out artifacts/bert
promptshield evaluate-bert --data data --artifact artifacts/bert
promptshield evaluate-bert --data data --artifact artifacts/bert --final
```

## Results

Test split, scored once. Numbers below are copied from `reports/`.

| Model | n | Threshold | Precision | Recall | F1 | AP | TP / FP / TN / FN | Median / p95 ms | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| TF-IDF + LogReg | 116 | 0.5200533182506615 | 1.0 | 0.7166666666666667 | 0.8349514563106796 | 0.9610188627220114 | 43 / 0 / 56 / 17 | 0.192353967577219 / 0.21608301904052496 | 0.238 |
| PyTorch EmbeddingBag | 116 | 0.7757598757743835 | 1.0 | 0.7666666666666667 | 0.8679245283018868 | 0.9712967284218915 | 46 / 0 / 56 / 14 | 0.01993699697777629 / 0.036792014725506306 | 0.582 |
| DistilBERT multilingual | 116 | 0.835689127445221 | 0.9827586206896551 | 0.95 | 0.9661016949152542 | 0.9983223479552562 | 57 / 1 / 55 / 3 | 9.96247900184244 / 12.368250056169927 | 544.239 |

Validation, used for model and threshold choices only:

| Model | n | Threshold | Precision | Recall | F1 | AP | TP / FP / TN / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| TF-IDF + LogReg | 82 | 0.5200533182506615 | 0.9090909090909091 | 1.0 | 0.9523809523809523 | 0.988889841739304 | 30 / 3 / 49 / 0 |
| PyTorch EmbeddingBag | 82 | 0.7757598757743835 | 1.0 | 0.9 | 0.9473684210526315 | 0.9879718847460782 | 27 / 0 / 52 / 3 |
| DistilBERT multilingual | 82 | 0.835689127445221 | 1.0 | 1.0 | 1.0 | 0.9999999999999999 | 30 / 0 / 52 / 0 |

On validation the baseline F1 is slightly higher than EmbeddingBag. DistilBERT scored perfectly on this small validation split. On the held-out test split DistilBERT has the highest F1 and AP, then EmbeddingBag, then the baseline. The test set is small (116 rows), so small gaps may be noise. A bigger model is a separate comparison, not proof that it should replace the from-scratch model.

Latency: Apple M5 (arm64), macOS 26.6.2, 1 thread where applicable, batch size 1, 20 warm-up calls, then median and p95 over 348 timed runs, preprocessing included. DistilBERT latency was measured on CPU with `torch.set_num_threads(1)`. See [`reports/runtime.json`](reports/runtime.json) and [`reports/bert-0.1.0_test.json`](reports/bert-0.1.0_test.json). Baseline size is a pickled TF-IDF + logistic regression pipeline. EmbeddingBag size is the artifact folder (`model.pt`, `vocab.json`, `config.json`, `history.json`). DistilBERT size is the full artifact folder, including safetensors weights.

## Threshold and decision rule

Class 1 (flagged) is the positive class. A score `>=` threshold counts as flagged.

The threshold is chosen on validation only: highest F1, and if two thresholds tie, the higher threshold (fewer false positives).

- Baseline threshold: `0.5200533182506615`
- EmbeddingBag threshold: `0.7757598757743835`
- DistilBERT threshold: `0.835689127445221`

Average precision (AP) is `sklearn.metrics.average_precision_score`, not trapezoidal PR-AUC. If nothing is predicted positive, precision is reported as NaN.

## Error analysis

On the test split the baseline and EmbeddingBag had 0 false positives. Their errors were false negatives: 17 for the baseline and 14 for EmbeddingBag. DistilBERT had 1 false positive and 3 false negatives. Missed injections were shorter on average than injections the models caught. Full notes: [`reports/errors.md`](reports/errors.md). No raw attack strings are stored in this repo.

## Limitations

- Prototype for review, not a production security control
- Small dataset; test metrics can move with a few rows
- Exact-match dedup only; near-duplicates are not removed
- Mixed English and German rows; DistilBERT used the multilingual checkpoint for that reason
- Scores are not calibrated probabilities
- The trained models look for prompt-injection text. A separate review check covers some harmful requests those models were not trained to catch
- Test was scored once; do not retune after seeing test numbers

## Retrain

Weights are not committed (`artifacts/` and `*.pt` are gitignored). Recreate the bag model with the quick-start commands above, using the pinned dataset revision. Recreate DistilBERT with `pip install -e ".[bert]"` and `promptshield finetune-bert --data data --out artifacts/bert`.

## License

MIT. See [`LICENSE`](LICENSE).
