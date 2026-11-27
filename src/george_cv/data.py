from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMAGE_SIZE = (224, 224)
CLASS_NAMES = ("non_georges", "georges")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def collect_paths(data_dir):
    root = Path(data_dir)
    paths, labels = [], []
    for class_name in CLASS_NAMES:
        folder = root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        label = int(class_name == "georges")
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(str(path.resolve()))
                labels.append(label)
    if not paths:
        raise RuntimeError(f"No supported images found in {root}")
    labels = np.asarray(labels, dtype=np.int32)
    if len(np.unique(labels)) != 2:
        raise RuntimeError("Both classes must contain images.")
    return np.asarray(paths), labels

def split_paths(paths, labels, seed=42, test_size=0.15, val_size=0.15):
    paths, labels = np.asarray(paths), np.asarray(labels, dtype=np.int32)
    if len(paths) != len(labels):
        raise ValueError("paths and labels must have equal length")
    train_p, temp_p, train_y, temp_y = train_test_split(
        paths, labels, test_size=test_size + val_size, random_state=seed, stratify=labels
    )
    relative_val = val_size / (test_size + val_size)
    val_p, test_p, val_y, test_y = train_test_split(
        temp_p, temp_y, test_size=1-relative_val, random_state=seed, stratify=temp_y
    )
    return {"train": (train_p, train_y), "validation": (val_p, val_y), "test": (test_p, test_y)}

def decode_image(path, image_size=IMAGE_SIZE):
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return tf.image.resize(image, image_size)


def datasets_from_split(split, image_size=IMAGE_SIZE, batch_size=32, seed=42):
    def decode(path, label):
        return decode_image(path, image_size), tf.cast(label, tf.float32)
    result = {}
    for name, (paths, labels) in split.items():
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if name == "train":
            ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        result[name] = ds
    return result

def make_datasets(data_dir, image_size=IMAGE_SIZE, batch_size=32, seed=42):
    paths, labels = collect_paths(data_dir)
    split = split_paths(paths, labels, seed=seed)
    datasets = datasets_from_split(split, image_size, batch_size, seed)
    info = {name: len(values[0]) for name, values in split.items()}
    info["class_counts"] = {"georges": int((labels == 1).sum()), "non_georges": int((labels == 0).sum())}
    return datasets["train"], datasets["validation"], datasets["test"], info


def load_frozen_split(root, split_record, verify=True):
    """Resolve a frozen snapshot, optionally verifying every file digest."""
    from .manifest import sha256
    from .splits import effective_label, validate_split

    root = Path(root).resolve()
    parts = split_record["parts"]
    validate_split(parts)
    result = {}
    for name, rows in parts.items():
        paths = []
        for row in rows:
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or invalid dataset path: {row['path']}")
            if verify and sha256(path) != row["sha256"]:
                raise ValueError(f"Image changed since freeze: {row['path']}")
            paths.append(str(path))
        result[name] = (paths, [effective_label(row) for row in rows])
    return result
