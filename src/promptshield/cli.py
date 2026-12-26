"""promptshield prepare | baseline | train | evaluate | predict"""
import argparse
import json
import sys
from pathlib import Path

from .data import prepare_splits, read_jsonl, save_splits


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


def main(argv=None):
    p = argparse.ArgumentParser(prog="promptshield")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare", help="audit, dedupe and freeze splits")
    s.add_argument("--out", default="data")
    s.add_argument("--revision", default=None, help="dataset commit hash to pin")
    s.add_argument("--from-dir", default=None, help="folder with train.jsonl and test.jsonl")
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_prepare)

    a = p.parse_args(argv)
    try:
        a.func(a)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
