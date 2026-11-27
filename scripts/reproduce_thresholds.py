"""Reproduce the legacy validation grid on the historical cohort."""
import argparse
from pathlib import Path

import tensorflow as tf

from george_cv.data import collect_paths, datasets_from_split, split_paths
from george_cv.manifest import read_json, sha256, write_json
from george_cv.metrics import metrics_from_probabilities, predict_dataset
from george_cv.runs import environment, new_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--name", required=True, action="append")
    parser.add_argument("--model", required=True, type=Path, action="append")
    args = parser.parse_args()
    if len(args.name) != len(args.model) or len(set(args.name)) != len(args.name):
        parser.error("Provide a unique name for each checkpoint")
    record = read_json(args.evaluation)
    if record["protocol"] != "historical_overlap":
        parser.error("This command only reproduces the legacy cohort")
    split = split_paths(*collect_paths("data/verified_v2"))
    test_paths, test_labels = split["test"]
    if ([sha256(path) for path in test_paths] != record["image_ids"] or
            test_labels.tolist() != record["labels"]):
        parser.error("Stored test scores use a different test cohort")
    validation = datasets_from_split({"validation": split["validation"]})["validation"]
    outcomes = {}
    for name, path in zip(args.name, args.model):
        entry = record["models"][name]
        digest = sha256(path)
        if digest != entry["model_sha256"]:
            parser.error(f"Unexpected checkpoint digest for {name}")
        model = tf.keras.models.load_model(path, compile=False)
        labels, scores = predict_dataset(model, validation)
        grid = [{"threshold": percent / 100,
                 "f1": metrics_from_probabilities(labels, scores, percent / 100)["f1"]}
                for percent in range(30, 71, 5)]
        threshold = max(grid, key=lambda row: row["f1"])["threshold"]
        outcomes[name] = {"model_sha256": digest, "validation_grid": grid,
                          "test": metrics_from_probabilities(
                              record["labels"], entry["probabilities"], threshold)}
    run = new_run("reports/runs", "historical-thresholds")
    write_json(run / "thresholds.json", {"protocol": "historical_overlap",
               "selection": "validation_f1_smallest_threshold_on_tie",
               "validation_image_ids": [sha256(path) for path in split["validation"][0]],
               "test_evaluation_sha256": sha256(args.evaluation), "environment": environment(),
               "models": outcomes})
    print(run)
    for name, result in outcomes.items():
        print(name, result["test"]["threshold"], result["test"]["f1"])


if __name__ == "__main__":
    main()
