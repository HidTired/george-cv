"""Build a dataset inventory without modifying its sources."""
import argparse
from pathlib import Path

from george_cv.manifest import HISTORICAL, build_manifest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--pair-reviews", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--distance", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if args.external and (Path(args.external).name != args.external or args.external in (*HISTORICAL, ".", "..")):
        parser.error("External dataset must be a new folder name under data/")
    versions = (*HISTORICAL, args.external) if args.external else HISTORICAL
    previous = ({row["image_id"]: row["group_id"] for row in read_json(args.previous)["images"]}
                if args.previous else None)
    evidence = read_json(args.evidence) if args.evidence else None
    reviews = read_json(args.pair_reviews) if args.pair_reviews else None
    result = build_manifest(args.root, versions, args.distance, evidence, previous, reviews)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f"Wrote {len(result['images'])} image occurrences to {args.output}")


if __name__ == "__main__":
    main()
