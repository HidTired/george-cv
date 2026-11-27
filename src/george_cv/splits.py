"""Reproducible splits and explicit external holdout validation."""
import random
from collections import defaultdict

from .manifest import HISTORICAL, source_key


def validate_split(parts):
    for key in ("image_id", "sha256", "group_id"):
        owners = {}
        for name, rows in parts.items():
            for row in rows:
                previous = owners.setdefault(row[key], name)
                if previous != name:
                    raise ValueError(f"{key} crosses {previous} and {name}: {row[key]}")


def create_split(manifest, version="verified_v2", external=None, seed=42, validation_fraction=0.15):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    if external and (external in HISTORICAL or external == version):
        raise ValueError("External test must have a distinct dataset version")
    by_id = defaultdict(list)
    for row in manifest["images"]:
        if row["version"] == version:
            by_id[row["image_id"]].append(row)
    if not by_id:
        raise ValueError(f"No images for {version}")
    groups = defaultdict(list)
    for candidates in by_id.values():
        if any("error" in row for row in candidates):
            raise ValueError(f"Undecodable training image: {candidates[0]['path']}")
        labels = {effective_label(row) for row in candidates}
        if len(labels) != 1:
            raise ValueError(f"Conflicting labels within {version}: {candidates[0]['image_id']}")
        row = candidates[0]
        groups[row["group_id"]].append(row)

    from sklearn.model_selection import StratifiedGroupKFold

    rows = [row for group in sorted(groups) for row in groups[group]]
    random.Random(seed).shuffle(rows)
    labels = [effective_label(row) for row in rows]
    group_ids = [row["group_id"] for row in rows]
    folds = min(len(groups), max(2, round(1 / validation_fraction)))
    if folds < 2:
        raise ValueError("Need at least two groups")
    best = None
    for train, validation in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
        group_ids, labels, group_ids
    ):
        if {labels[i] for i in train} != {0, 1} or {labels[i] for i in validation} != {0, 1}:
            continue
        loss = sum(abs(sum(labels[i] == label for i in validation) -
                       labels.count(label) * validation_fraction) for label in (0, 1))
        if best is None or loss < best[0]:
            best = (loss, train, validation)
    if best is None:
        raise ValueError("No grouped fold contains both labels in train and validation")
    parts = {"train": [rows[i] for i in best[1]], "validation": [rows[i] for i in best[2]]}
    if external:
        parts["test"] = external_test(manifest, external)
    validate_split(parts)
    return {"schema_version": 1, "dataset_version": version, "seed": seed,
            "external_version": external, "historical_scope": sorted(manifest["versions"]),
            "validation_fraction_target": validation_fraction, "parts": parts}


def effective_label(row):
    return row["observed_label"] if row["confirmed_label"] is None else row["confirmed_label"]


def external_test(manifest, external):
    if not set(HISTORICAL).issubset(manifest["versions"]):
        raise ValueError("External test requires inventory of all four historical datasets")
    reference = [row for row in manifest["images"] if row["version"] != external]
    if not set(HISTORICAL).issubset({row["version"] for row in reference}):
        raise ValueError("External test requires populated historical datasets")
    reference_groups = {row["group_id"] for row in reference}
    reference_hashes = {row["sha256"] for row in reference}
    reference_sources = {source_key(source) for row in reference for source in row["sources"]}
    candidates = {}
    for row in manifest["images"]:
        if row["version"] != external:
            continue
        if row["confirmed_label"] not in (0, 1) or not row["source_verified"] or not row["sources"] or "error" in row:
            raise ValueError(f"External entry lacks usable image, confirmed label or source: {row['path']}")
        if (row["group_id"] in reference_groups or row["sha256"] in reference_hashes or
                any(source_key(source) in reference_sources for source in row["sources"])):
            raise ValueError(f"External group overlaps reference corpus: {row['path']}")
        previous = candidates.setdefault(row["image_id"], row)
        if effective_label(previous) != effective_label(row):
            raise ValueError(f"External copy has conflicting confirmed labels: {row['path']}")
    if {effective_label(row) for row in candidates.values()} != {0, 1}:
        raise ValueError("External test must contain both confirmed classes")
    return list(candidates.values())


def project_training_variant(manifest, reference, version):
    """Keep reference validation/test exactly fixed and sample only training groups."""
    held_out = {row["group_id"] for name in ("validation", "test")
                for row in reference["parts"].get(name, [])}
    selected = {}
    for row in manifest["images"]:
        if row["version"] != version or row["group_id"] in held_out:
            continue
        if "error" in row:
            raise ValueError(f"Undecodable training image: {row['path']}")
        previous = selected.setdefault(row["image_id"], row)
        if effective_label(previous) != effective_label(row):
            raise ValueError(f"Resolve exact duplicate label conflict: {row['path']}")
    if {effective_label(row) for row in selected.values()} != {0, 1}:
        raise ValueError("Training variant must contain both classes")
    parts = {**reference["parts"], "train": list(selected.values())}
    validate_split(parts)
    return {**reference, "dataset_version": version, "parts": parts}
