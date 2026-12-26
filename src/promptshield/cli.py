"""promptshield prepare | baseline | train | evaluate | predict"""
import argparse
import json
import sys
from pathlib import Path

from .data import prepare_splits, read_jsonl, save_splits


def _load_split(data_dir, name):
    path = Path(data_dir) / f"{name}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run 'promptshield prepare' first.")
    return read_jsonl(path)


def _split_id(data_dir):
    return json.loads((Path(data_dir) / "split_manifest.json").read_text())["split_id"]


def _write_report(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def cmd_prepare(a):
    if a.from_dir:  # local files with 'text' and 'label' (used for tests and offline work)
        dev, test = read_jsonl(Path(a.from_dir) / "train.jsonl"), read_jsonl(Path(a.from_dir) / "test.jsonl")
    else:
        from .data import load_hf

        if not a.revision:
            raise ValueError("Pass --revision <dataset-commit-hash> or --from-dir")
        dev, test = load_hf(a.revision)
    train, val, test, manifest = prepare_splits(dev, test, seed=a.seed)
    manifest["source"] = a.from_dir or f"deepset/prompt-injections@{a.revision}"
    manifest = save_splits(train, val, test, manifest, a.out)
    print(json.dumps({k: manifest[k] for k in ("split_id", "used_rows", "class_counts",
                      "removed_dev_overlapping_test", "removed_exact_duplicates")}, indent=2))


def cmd_baseline(a):
    from .baseline import run_baseline

    test = _load_split(a.data, "test") if a.final else None
    result = run_baseline(_load_split(a.data, "train"), _load_split(a.data, "val"), test)
    result["split_id"] = _split_id(a.data)
    _write_report(result, Path(a.reports) / "baseline.json")
    print(json.dumps(result, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="promptshield")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare", help="audit, dedupe and freeze splits")
    s.add_argument("--out", default="data")
    s.add_argument("--revision", default=None, help="dataset commit hash to pin")
    s.add_argument("--from-dir", default=None, help="folder with train.jsonl and test.jsonl")
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("baseline", help="TF-IDF + logistic regression")
    s.add_argument("--data", default="data")
    s.add_argument("--reports", default="reports")
    s.add_argument("--final", action="store_true", help="also score the test split (once)")
    s.set_defaults(func=cmd_baseline)

    a = p.parse_args(argv)
    try:
        a.func(a)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
