"""Train from a frozen grouped split and save a standalone run."""
import argparse
from pathlib import Path

import tensorflow as tf

from george_cv.data import datasets_from_split, load_frozen_split
from george_cv.manifest import read_json, sha256, write_json
from george_cv.model import build_model
from george_cv.runs import environment, new_run
from george_cv.splits import validate_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--runs", type=Path, default=Path("reports/runs"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights", default="imagenet", choices=("imagenet",))
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    record = read_json(args.split)
    validate_split(record["parts"])
    record["parts"] = {key: record["parts"][key] for key in ("train", "validation")}
    split = load_frozen_split(args.root, record)
    if any(set(labels) != {0, 1} for _, labels in split.values()):
        parser.error("Train and validation must both contain both classes")
    tf.keras.utils.set_random_seed(record["seed"])
    tf.config.experimental.enable_op_determinism()
    datasets = datasets_from_split(split, batch_size=args.batch_size, seed=record["seed"])
    model = build_model(weights=args.weights)
    run = new_run(args.runs, "train")
    checkpoint = run / "best.keras"
    write_json(run / "config.json", {"environment": environment(), "split_sha256": sha256(args.split),
               "manifest_sha256": record["manifest_sha256"], "dataset": record["dataset_version"],
               "seed": record["seed"], "epochs": args.epochs, "batch_size": args.batch_size,
               "weights": args.weights, "image_size": [224, 224], "model": "MobileNetV2",
               "optimizer": "Adam", "learning_rate": 0.001, "loss": "binary_crossentropy",
               "checkpoint_monitor": "val_loss", "patience": 3})
    history = model.fit(datasets["train"], validation_data=datasets["validation"], epochs=args.epochs,
        callbacks=[tf.keras.callbacks.CSVLogger(run / "history.csv"),
                   tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3),
                   tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True)])
    best_epoch = min(range(len(history.history["val_loss"])), key=history.history["val_loss"].__getitem__)
    write_json(run / "model.json", {"path": checkpoint.name, "sha256": sha256(checkpoint),
               "best_epoch": best_epoch + 1, "val_loss": history.history["val_loss"][best_epoch]})
    print(run)


if __name__ == "__main__":
    main()
