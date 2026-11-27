"""Versioned image inventory and conservative duplicate groups."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from PIL import Image, ImageOps

CLASSES = ("non_georges", "georges")
SUFFIXES = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}
HISTORICAL = ("raw", "cleaned", "verified", "verified_v2")
SCHEMA = 1


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def difference_hash(image):
    pixels = ImageOps.exif_transpose(image).convert("L").resize(
        (9, 8), Image.Resampling.LANCZOS
    ).tobytes()
    bits = (pixels[y * 9 + x] > pixels[y * 9 + x + 1] for y in range(8) for x in range(8))
    return int("".join(str(int(bit)) for bit in bits), 2)


def inspect_image(path):
    # Match the project decoder's supported static formats.
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        if image.format not in {"JPEG", "PNG", "BMP"}:
            raise ValueError(f"Unsupported training format: {image.format}")
        return {"format": image.format, "width": image.width, "height": image.height,
                "dhash": f"{difference_hash(image):016x}"}


def historical_sources(root):
    by_name = defaultdict(set)
    for label in CLASSES:
        path = root / "data" / f"{label}.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for index, row in enumerate(row for row in csv.reader(stream) if row and row[0].strip()):
                url = row[0].strip()
                if urlsplit(url).scheme not in {"http", "https"}:
                    continue
                suffix = hashlib.sha1(url.encode()).hexdigest()[:10]
                by_name[f"{index:05d}_{suffix}"].add(url)
    return by_name


def inventory(root, versions, evidence=None):
    root = Path(root)
    evidence = evidence or {}
    sources = historical_sources(root)
    rows = []
    cache = {}
    for version in versions:
        for label_index, label in enumerate(CLASSES):
            folder = root / "data" / version / label
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                    continue
                relative = path.relative_to(root).as_posix()
                record = evidence.get(relative, {})
                digest = sha256(path)
                if digest not in cache:
                    try:
                        cache[digest] = inspect_image(path)
                    except (OSError, ValueError, SyntaxError) as error:
                        cache[digest] = {"error": str(error)}
                source_urls = sorted(sources.get(path.stem, ())) if version in HISTORICAL else []
                confirmed = record.get("label")
                valid_record = (record.get("sha256") == digest and bool(record.get("review")) and
                                confirmed in CLASSES)
                rows.append({
                    "path": relative, "version": version, "observed_label": label_index,
                    "image_id": digest, "sha256": digest,
                    "confirmed_label": CLASSES.index(confirmed) if valid_record else None,
                    "review": record.get("review") if valid_record else None,
                    "sources": source_urls + ([record["source"]] if valid_record and record.get("source") else []),
                    "source_verified": bool(valid_record and record.get("source")),
                    **cache[digest],
                })
    unknown = set(evidence) - {row["path"] for row in rows}
    if unknown:
        raise ValueError(f"Evidence references unknown files: {sorted(unknown)[:5]}")
    return rows


CANONICAL = re.compile(r"^[0-9a-f]{64}$")


def source_key(source):
    url = urlsplit(source)
    if url.scheme in {"http", "https"}:
        return urlunsplit((url.scheme.lower(), url.netloc.lower(), url.path, url.query, ""))
    return source


def group_inventory(rows, distance=4, previous=None, pair_reviews=None):
    """Use candidate edges conservatively for split isolation, never to assign labels."""
    if not 0 <= distance <= 8:
        raise ValueError("distance must be in [0, 8]")
    representatives = {row["image_id"]: row for row in rows}
    parent = {key: key for key in representatives}
    pair_reviews = pair_reviews or {}
    for key, review in pair_reviews.items():
        pair = key.split(":")
        if (len(pair) != 2 or pair[0] >= pair[1] or set(pair) - parent.keys()
                or review.get("decision") not in {"same", "different"} or not review.get("review")):
            raise ValueError(f"Invalid owner-reviewed pair: {key}")
    if previous and any(review["decision"] == "different" for review in pair_reviews.values()):
        raise ValueError("Rejected visual links require a fresh group snapshot without --previous")

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    previous_groups = defaultdict(list)
    for key, group in (previous or {}).items():
        if not CANONICAL.fullmatch(group):
            raise ValueError("Invalid previous group ID")
        if key in parent:
            previous_groups[group].append(key)
    for keys in previous_groups.values():
        for key in keys[1:]:
            union(keys[0], key)

    by_source = {}
    for row in rows:
        for source in row["sources"]:
            key = source_key(source)
            union(row["image_id"], by_source.setdefault(key, row["image_id"]))

    buckets = defaultdict(list)
    candidates = []
    for key, row in sorted(representatives.items()):
        if "dhash" not in row:
            continue
        fingerprint = int(row["dhash"], 16)
        band_keys = []
        for index in range(distance + 1):
            start = index * 64 // (distance + 1)
            end = (index + 1) * 64 // (distance + 1)
            band_keys.append((index, (fingerprint >> start) & ((1 << (end - start)) - 1)))
        for other, other_hash in sorted({item for band in band_keys for item in buckets[band]}):
            gap = (fingerprint ^ other_hash).bit_count()
            if gap <= distance:
                candidates.append({"left": other, "right": key, "distance": gap})
                if pair_reviews.get(f"{other}:{key}", {}).get("decision") != "different":
                    union(key, other)
        for band in band_keys:
            buckets[band].append((key, fingerprint))

    for key, review in pair_reviews.items():
        if review["decision"] == "same":
            union(*key.split(":"))
    unresolved = [key for key, review in pair_reviews.items()
                  if review["decision"] == "different" and
                  len({find(image_id) for image_id in key.split(":")}) == 1]

    old_ids = defaultdict(set)
    for group, keys in previous_groups.items():
        old_ids[find(keys[0])].add(group)
    groups = {key: min(old_ids[find(key)] or {find(key)}) for key in parent}
    redirects = {group: groups[keys[0]] for group, keys in previous_groups.items()
                 if group != groups[keys[0]]}
    labels = defaultdict(set)
    occurrences = defaultdict(list)
    for row in rows:
        row["group_id"] = groups[row["image_id"]]
        # Keep effective and observed label conflicts visible independently.
        labels[row["image_id"]].add(row["observed_label"])
        occurrences[row["image_id"]].append(row["path"])
    return {"near_duplicate_candidates": candidates, "group_redirects": redirects,
            "owner_pair_reviews": pair_reviews, "rejected_pairs_still_connected": unresolved,
            "exact_duplicates": {key: paths for key, paths in occurrences.items() if len(paths) > 1},
            "observed_label_conflicts": sorted(key for key, values in labels.items() if len(values) > 1)}


def build_manifest(root, versions=HISTORICAL, distance=4, evidence=None, previous=None, pair_reviews=None):
    rows = inventory(root, versions, evidence)
    audit = group_inventory(rows, distance, previous, pair_reviews)
    return {"schema_version": SCHEMA, "versions": list(versions), "distance": distance,
            "images": rows, "integrity": audit}
