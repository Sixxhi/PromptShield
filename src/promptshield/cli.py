"""promptshield prepare | baseline | train | evaluate | predict | finetune-bert | evaluate-bert | serve"""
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


def cmd_train(a):
    from .train import train_bag

    config, val_metrics = train_bag(
        _load_split(a.data, "train"), _load_split(a.data, "val"), a.out,
        dim=a.dim, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, seed=a.seed,
        split_id=_split_id(a.data),
    )
    print(json.dumps({"artifact": a.out, "threshold": config["threshold"],
                      "validation": val_metrics}, indent=2))


def cmd_evaluate(a):
    from .evaluate import latency_ms, metrics_at
    from .predict import Classifier

    clf = Classifier(a.artifact)
    if clf.config["split_id"] != _split_id(a.data):
        raise ValueError("Artifact was trained on a different split")
    split = "test" if a.final else "val"
    rows = _load_split(a.data, split)
    scores = clf.scores([r["text"] for r in rows])
    result = {"model": clf.config["model_version"], "split": split, "split_id": clf.config["split_id"],
              "metrics": metrics_at([r["label"] for r in rows], scores, clf.config["threshold"])}
    if a.final:
        import torch
        torch.set_num_threads(1)
        texts = [r["text"] for r in rows]
        result["latency"] = {**latency_ms(clf.classify, texts), "threads": 1, "batch_size": 1,
                             "includes_preprocessing": True}
        result["artifact_mb"] = round(sum(f.stat().st_size for f in Path(a.artifact).glob("*")) / 1e6, 3)
    _write_report(result, Path(a.reports) / f"{result['model']}_{split}.json")
    print(json.dumps(result, indent=2))


def cmd_predict(a):
    from .predict import Classifier
    from .review import apply_review

    print(json.dumps(apply_review(Classifier(a.artifact).classify(a.text), a.text)))


def cmd_finetune_bert(a):
    from .finetune_bert import run

    metrics, meta = run(
        data_dir=a.data, out_dir=a.out, epochs=a.epochs, lr=a.lr,
        batch_size=a.batch_size, seed=a.seed,
    )
    print(json.dumps({
        "artifact": a.out,
        "threshold": meta["threshold"],
        "split_id": meta["split_id"],
        "device": meta["device"],
        "truncation": meta["truncation"],
        "validation": metrics,
    }, indent=2))


def cmd_serve(a):
    from .server import serve

    serve(root=a.root, host=a.host, port=a.port)


def cmd_evaluate_bert(a):
    from .evaluate import latency_ms, metrics_at
    from .finetune_bert import BertClassifier

    clf = BertClassifier(a.artifact)
    if clf.config["split_id"] != _split_id(a.data):
        raise ValueError("Artifact was trained on a different split")
    split = "test" if a.final else "val"
    rows = _load_split(a.data, split)
    scores = clf.scores([r["text"] for r in rows])
    result = {
        "model": clf.config["model_version"],
        "split": split,
        "split_id": clf.config["split_id"],
        "base_model": clf.config["base_model"],
        "revision": clf.config["revision"],
        "metrics": metrics_at([r["label"] for r in rows], scores, clf.config["threshold"]),
    }
    if a.final:
        import torch
        torch.set_num_threads(1)
        texts = [r["text"] for r in rows]
        result["latency"] = {
            **latency_ms(clf.classify, texts),
            "threads": 1,
            "batch_size": 1,
            "includes_preprocessing": True,
        }
        result["artifact_mb"] = round(
            sum(f.stat().st_size for f in Path(a.artifact).rglob("*") if f.is_file()) / 1e6, 3
        )
    _write_report(result, Path(a.reports) / f"{result['model']}_{split}.json")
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

    s = sub.add_parser("train", help="train the PyTorch bag model")
    s.add_argument("--data", default="data")
    s.add_argument("--out", default="artifacts/bag")
    s.add_argument("--dim", type=int, default=64)
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--lr", type=float, default=5e-3)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate", help="score an artifact on validation, or test with --final")
    s.add_argument("--data", default="data")
    s.add_argument("--artifact", required=True)
    s.add_argument("--reports", default="reports")
    s.add_argument("--final", action="store_true")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("predict", help="classify one text")
    s.add_argument("--artifact", required=True, help="trusted local artifact folder")
    s.add_argument("text")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("finetune-bert", help="optional: fine-tune multilingual DistilBERT")
    s.add_argument("--data", default="data")
    s.add_argument("--out", default="artifacts/bert")
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_finetune_bert)

    s = sub.add_parser("evaluate-bert", help="score a DistilBERT artifact on validation, or test with --final")
    s.add_argument("--data", default="data")
    s.add_argument("--artifact", default="artifacts/bert")
    s.add_argument("--reports", default="reports")
    s.add_argument("--final", action="store_true")
    s.set_defaults(func=cmd_evaluate_bert)

    s = sub.add_parser("serve", help="open the local results dashboard")
    s.add_argument("--root", default=".", help="project folder with reports/ and artifacts/")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(func=cmd_serve)

    a = p.parse_args(argv)
    try:
        a.func(a)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
