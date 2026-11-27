"""Evaluate fixed checkpoints at a predeclared common threshold."""
import argparse
from pathlib import Path

import tensorflow as tf

from george_cv.data import collect_paths, datasets_from_split, load_frozen_split, split_paths
from george_cv.manifest import read_json, sha256, write_json
from george_cv.metrics import metrics_from_probabilities, predict_dataset
from george_cv.model import load_binary_model
from george_cv.runs import environment, new_run
from george_cv.splits import external_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", type=Path)
    mode.add_argument("--historical", action="store_true")
    parser.add_argument("--manifest", type=Path, help="Inventory used to freeze an external split")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--runs", type=Path, default=Path("reports/runs"))
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--name", action="append", required=True)
    args = parser.parse_args()
    if len(args.model) != len(args.name) or len(set(args.name)) != len(args.name):
        parser.error("Provide one unique --name for each --model")
    if args.historical:
        cohort = "historical_overlap"
        paths, labels = split_paths(*collect_paths(args.root / "data/verified_v2"))["test"]
        ids = [sha256(path) for path in paths]
        split_digest = None
    else:
        record = read_json(args.split)
        if not record.get("external_version") or "test" not in record["parts"]:
            parser.error("Evaluation requires a frozen external test")
        cohort = "external_against_inventory"
        if not args.manifest or sha256(args.manifest) != record["manifest_sha256"]:
            parser.error("Provide the exact --manifest used to freeze the split")
        expected = external_test(read_json(args.manifest), record["external_version"])
        if expected != record["parts"]["test"]:
            parser.error("External test does not match the audited manifest")
        paths, labels = load_frozen_split(args.root, record)["test"]
        ids = [row["image_id"] for row in record["parts"]["test"]]
        split_digest = sha256(args.split)
    for path in args.model:
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    evaluations = {}
    for name, path in zip(args.name, args.model):
        try:
            model, image_size = load_binary_model(path)
            if image_size != (224, 224):
                raise ValueError("Expected the 224 x 224 evaluation input")
            data = datasets_from_split({"test": (paths, labels)}, image_size=image_size)["test"]
            y, probabilities = predict_dataset(model, data)
            metrics = metrics_from_probabilities(y, probabilities, 0.5)
        except (OSError, ValueError, tf.errors.OpError) as error:
            parser.error(f"{name}: {error}")
        evaluations[name] = {"model_sha256": sha256(path),
                             "metrics": metrics,
                             "probabilities": probabilities.tolist()}
    run = new_run(args.runs, "evaluation")
    write_json(run / "evaluation.json", {
        "protocol": cohort, "threshold_policy": "predeclared_common_0.50",
        "split_sha256": split_digest, "environment": environment(),
        "image_ids": ids, "labels": [int(label) for label in labels],
        "models": evaluations,
    })
    print(run)


if __name__ == "__main__":
    main()
