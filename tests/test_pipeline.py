import tempfile
import unittest
from pathlib import Path

import tensorflow as tf
from PIL import Image

from george_cv.data import datasets_from_split, load_frozen_split
from george_cv.manifest import read_json, sha256, write_json
from george_cv.metrics import metrics_from_probabilities, select_threshold
from george_cv.predict import predict_image
from george_cv.reporting import aggregate_evaluation
from george_cv.runs import new_run


class PipelineTests(unittest.TestCase):
    def test_metrics_and_report(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.2, 0.3, 0.2, 0.8, 0.9]
        result = metrics_from_probabilities(labels, scores)
        self.assertEqual(result["class_order"], ["non_georges", "georges"])
        self.assertEqual(result["confusion_matrix"], [[3, 0], [1, 2]])
        self.assertEqual((result["tn"], result["fp"], result["fn"], result["tp"]), (3, 0, 1, 2))
        self.assertAlmostEqual(result["accuracy"], 5 / 6)
        self.assertAlmostEqual(result["precision"], 1)
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["f1"], 0.8)
        self.assertAlmostEqual(result["roc_auc"], 5 / 6)
        self.assertAlmostEqual(result["average_precision"], 13 / 15)
        self.assertEqual(select_threshold(labels, scores), 0.5)
        with self.assertRaises(ValueError):
            metrics_from_probabilities([0, 0.2], [0.1, 0.8])
        aggregate = aggregate_evaluation({"protocol": "test", "threshold_policy": "fixed",
            "labels": labels, "models": {"example": {"metrics": result,
                                                      "probabilities": scores, "model_sha256": "test"}}})
        self.assertEqual(aggregate["n_samples"], 6)
        self.assertNotIn("probabilities", aggregate["models"]["example"])

    def test_model_load_dataset_and_single_prediction_are_equivalent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "test.png"
            Image.linear_gradient("L").resize((37, 23)).convert("RGB").save(image)
            model_path = root / "small.keras"
            model = tf.keras.Sequential([
                tf.keras.Input((8, 8, 3)),
                tf.keras.layers.Rescaling(1 / 255),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(1, activation="sigmoid", kernel_initializer="ones"),
            ])
            model.save(model_path)
            digest = sha256(image)
            record = {"parts": {"test": [{"path": image.name, "image_id": digest, "group_id": digest,
                "sha256": digest, "observed_label": 1, "confirmed_label": None}]}}
            split = load_frozen_split(root, record)
            images, labels = next(iter(datasets_from_split(split, image_size=(8, 8))["test"]))
            self.assertEqual(int(labels.numpy()[0]), 1)
            expected = float(model(images, training=False).numpy()[0, 0])
            self.assertAlmostEqual(predict_image(image, model_path)["probability_georges"], expected)
            image.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "changed"):
                load_frozen_split(root, record)

    def test_prediction_rejects_incompatible_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "invalid.keras"
            model = tf.keras.Sequential([tf.keras.Input((8, 8, 3)),
                                         tf.keras.layers.GlobalAveragePooling2D(),
                                         tf.keras.layers.Dense(2)])
            model.save(model_path)
            with self.assertRaisesRegex(ValueError, "one binary probability"):
                predict_image("unused.png", model_path)

    def test_run_results_are_readable_and_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = new_run(tmp, "test"), new_run(tmp, "test")
            self.assertNotEqual(first, second)
            path = first / "metrics.json"
            write_json(path, {"schema_version": 2})
            self.assertEqual(read_json(path), {"schema_version": 2})
            with self.assertRaises(FileExistsError):
                write_json(path, {})
