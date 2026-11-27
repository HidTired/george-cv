"""Freeze group-aware training and validation, plus an optional external test."""
import argparse
from pathlib import Path

from george_cv.manifest import read_json, sha256, write_json
from george_cv.splits import create_split, project_training_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="verified_v2")
    parser.add_argument("--external")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--reference-split", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    manifest = read_json(args.manifest)
    digest = sha256(args.manifest)
    if args.reference_split:
        if args.external:
            parser.error("The reference split already fixes the external cohort")
        reference = read_json(args.reference_split)
        if reference["manifest_sha256"] != digest:
            parser.error("Reference split belongs to a different manifest")
        result = project_training_variant(manifest, reference, args.dataset)
        result["reference_split_sha256"] = sha256(args.reference_split)
    else:
        result = create_split(manifest, args.dataset, args.external, args.seed,
                              args.validation_fraction)
    result["manifest_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print({key: len(rows) for key, rows in result["parts"].items()})


if __name__ == "__main__":
    main()
