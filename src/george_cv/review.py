"""Offline review sheets and explicit owner decisions."""
import base64
import csv
import html
import io
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from .manifest import CLASSES, sha256

PAIR_FIELDS = ("left", "right", "decision", "review")
LABEL_FIELDS = ("path", "sha256", "label", "source", "review")
PAIR_DECISIONS = {"same", "different"}


def review_image(root, row):
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root) or sha256(path) != row["sha256"]:
        raise ValueError(f"Image path or content changed: {row['path']}")
    return path


def thumbnail(root, row):
    with Image.open(review_image(root, row)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((340, 250))
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=83)
    return base64.b64encode(output.getvalue()).decode("ascii")


def write_sheet(root, manifest, directory, mode, version=None, offset=0, limit=30):
    root = Path(root).resolve()
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Use a nonnegative offset and a page size from 1 to 100")
    by_id = defaultdict(list)
    for row in manifest["images"]:
        by_id[row["image_id"]].append(row)
    if mode == "pairs":
        pairs = manifest["integrity"]["near_duplicate_candidates"]
        if version:
            pairs = [pair for pair in pairs if any(row["version"] == version for key in
                     (pair["left"], pair["right"]) for row in by_id[key])]
        def order(pair):
            rows = by_id[pair["left"]] + by_id[pair["right"]]
            return (len({row["observed_label"] for row in rows}) == 1, pair["distance"],
                    pair["left"], pair["right"])
        items = sorted(pairs, key=order)[offset:offset + limit]
        entries = [(f"Distance {pair['distance']}", [by_id[pair[key]] for key in ("left", "right")],
                    {key: pair[key] for key in ("left", "right")}) for pair in items]
        fields = PAIR_FIELDS
        instructions = "Use same or different and enter an owner review reference. Leave undecided rows blank."
    elif mode == "labels":
        rows = [row for row in manifest["images"] if not row.get("error") and
                (version is None or row["version"] == version)]
        conflicts = set(manifest["integrity"]["observed_label_conflicts"])
        rows.sort(key=lambda row: (row["image_id"] not in conflicts, row["path"]))
        entries = [("Label review", [by_id[row["image_id"]]], {key: row[key] for key in
                    ("path", "sha256")}) for row in rows[offset:offset + limit]]
        fields = LABEL_FIELDS
        instructions = "Enter georges or non_georges only for images you reviewed. Enter your review reference and verified source where known."
    else:
        raise ValueError("Unknown review mode")
    if not entries:
        raise ValueError("No items in this review page")
    cards = []
    navigation = []
    for index, (heading, groups, record) in enumerate(entries, 1):
        number = offset + index
        navigation.append(f'<a href="#item-{number}">{number}</a>')
        figures = []
        for side, rows in enumerate(groups):
            row = next((item for item in rows if item["path"] == record.get("path")), rows[0])
            caption = " | ".join(sorted({f"{item['version']}: {CLASSES[item['observed_label']]}" for item in rows}))
            title = ("Image A", "Image B")[side] if mode == "pairs" else "Image"
            original = html.escape(review_image(root, row).as_uri(), quote=True)
            figures.append(f'<figure><img loading="lazy" src="data:image/jpeg;base64,{thumbnail(root, row)}" '
                           f'alt="{title} for item {number}"><figcaption><strong>{title}</strong> '
                           f'<a href="{original}" target="_blank" rel="noopener">Open full image</a>'
                           f'<p>{html.escape(caption)}<br><code>{html.escape(row["path"])}</code></p></figcaption></figure>')
        cards.append(f'<section id="item-{number}"><h2>{number}. {heading}</h2>'
                     f'<p class="row">CSV data row {index} (line {index + 1})</p>'
                     f'<div class="grid">{"".join(figures)}</div><a href="#top">Back to index</a></section>')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><title>George CV review</title><style>
body{font:16px system-ui;margin:2rem auto;padding:0 1rem;max-width:920px;color:#142636;background:#f3f7fa}
section{background:white;padding:1rem 1.5rem;margin:1rem 0;border-radius:12px}
section:target{outline:2px solid #155e75} .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:1rem}
figure{margin:0;min-width:0} img{display:block;max-width:100%;height:auto} code{overflow-wrap:anywhere}
nav{display:flex;flex-wrap:wrap;gap:.4rem;margin:1rem 0} nav a{padding:.35rem .6rem;background:white;border-radius:6px}
a{color:#15516a} :focus-visible{outline:3px solid #a04a11;outline-offset:3px} .row{color:#465765}
</style><main id="top"><h1>George CV image review</h1>"""
    (directory / "review.html").write_text(page + f'<p>{instructions}</p><p><a href="decisions.csv">Open decisions CSV</a></p>'
                                     + '<nav aria-label="Jump to item">' + "".join(navigation) + "</nav>"
                                     + "".join(cards) + "</main>", encoding="utf-8")
    with (directory / "decisions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(record for _, _, record in entries)
    return len(entries)


def import_decisions(root, manifest, csv_path, mode):
    """Translate completed owner rows. Blank rows contribute no evidence."""
    root = Path(root).resolve()
    by_path = {row["path"]: row for row in manifest["images"]}
    ids = {row["image_id"] for row in manifest["images"]}
    output = {}
    fields = PAIR_FIELDS if mode == "pairs" else LABEL_FIELDS
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError("Unexpected review CSV columns")
        for entry in reader:
            if None in entry:
                raise ValueError("Unexpected extra CSV fields")
            entry = {key: (value or "").strip() for key, value in entry.items()}
            choice = entry["decision" if mode == "pairs" else "label"]
            if not choice:
                continue
            if not entry["review"]:
                raise ValueError("Completed decision requires an owner review reference")
            if mode == "pairs":
                a, b = sorted((entry["left"], entry["right"]))
                if a == b or {a, b} - ids or choice not in PAIR_DECISIONS:
                    raise ValueError("Invalid reviewed pair")
                key = f"{a}:{b}"
                result = {"decision": choice, "review": entry["review"]}
            else:
                key = entry["path"]
                row = by_path.get(key)
                if not row or entry["sha256"] != row["sha256"] or choice not in CLASSES:
                    raise ValueError("Invalid reviewed label or digest")
                review_image(root, row)
                result = {field: entry[field] for field in LABEL_FIELDS if field != "path"}
            if key in output and output[key] != result:
                raise ValueError(f"Conflicting review decisions: {key}")
            output[key] = result
    if not output:
        raise ValueError("No completed owner decisions")
    return output
