"""Classify a single image with the same decoder as training."""
import argparse

import tensorflow as tf

from .data import decode_image
from .model import load_binary_model


def predict_image(image_path, model_path, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    model, image_size = load_binary_model(model_path)
    image = decode_image(str(image_path), image_size)
    probability = float(model(image[None, ...], training=False).numpy()[0, 0])
    if not 0 <= probability <= 1:
        raise ValueError("Model returned a non-finite or out-of-range probability")
    label = "georges" if probability >= threshold else "non_georges"
    return {"label": label, "probability_georges": probability, "threshold": threshold}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        result = predict_image(args.image, args.model, args.threshold)
    except (OSError, ValueError, tf.errors.OpError) as error:
        parser.error(str(error))
    print(result)


if __name__ == "__main__":
    main()
