"""Export a local provenance journal from a versioned manifest."""
import argparse
from pathlib import Path

from george_cv.manifest import read_json, sha256, write_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for image in read_json(args.manifest)["images"]:
        rows.append({key: image[key] for key in ("path", "version", "image_id", "sources",
                    "source_verified", "observed_label", "confirmed_label", "review")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"schema_version": 1, "manifest_sha256": sha256(args.manifest),
                            "entries": rows})
