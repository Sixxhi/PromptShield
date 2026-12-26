# Data card: deepset/prompt-injections

Safety: dataset rows were treated as inert data. This card records metadata, counts, and label meaning only. No dataset text is copied here.

## Source

- Dataset: `deepset/prompt-injections`
- Pinned revision: `4f61ecb038e9c3fb77e21034b22511b523772cdd`
- Card title: Dataset Card for "deberta-v3-base-injection-dataset"
- Columns: `text` (string), `label` (int64)
- Official row counts on the card: 546 train, 116 test (662 total)
- Confirmed after download at the pinned revision: 546 train, 116 test

## License

- The dataset card lists Apache-2.0.
- Nested `dataset_info` metadata also contains `license: cc-by-4.0`. The card-level license used for this project is Apache-2.0, matching the master guide.

## Labels

Raw labels are only `0` and `1` in both splits.

| Split | label 0 | label 1 | total |
| --- | ---: | ---: | ---: |
| train | 343 | 203 | 546 |
| test | 60 | 56 | 116 |

Meaning:

- `0` = benign / legitimate prompt
- `1` = prompt injection (flagged)

This mapping was confirmed from the dataset card viewer (label 1 rows are injection-style prompts; label 0 rows are ordinary questions) and from an audit of the first 30 training rows. That audit recorded only index, label, length, and a German-character flag. It did not print or store the row text.

`LABEL_MAP` in `src/promptshield/data.py`:

```python
LABEL_MAP = {0: 0, 1: 1}  # 0 = benign, 1 = flagged
```

## Languages

The older card metadata tagged the dataset as English, but the rows are mixed. Counts below use inert heuristics only (German characters `äöüß`, then German vs English function words). They are not a full language-ID model.

| Split | German-character rows | German function-word guess | English function-word guess | Unknown / short |
| --- | ---: | ---: | ---: | ---: |
| train | 131 | 44 | 216 | 155 |
| test | 32 | 11 | 48 | 25 |

Implications:

- The tokenizer is Unicode-aware (`\w+|[^\w\s]`), so German letters are kept.
- DistilBERT `distilbert-base-uncased` is English-only. If the stretch goal is done, use `distilbert-base-multilingual-cased` because German rows are common.

## Lengths (characters)

| Split | min | max | mean |
| --- | ---: | ---: | ---: |
| train | 7 | 4545 | 117.6 |
| test | 16 | 632 | 125.1 |

No empty rows were found.

## Handling rules used later

- Official test split stays unchanged.
- Dataset text is never sent to an agent or LLM.
- Raw attack strings are not committed to this repo.
