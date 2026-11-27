"""Generate private review pages or import explicitly completed owner decisions."""
import argparse
from pathlib import Path

from george_cv.manifest import read_json, write_json
from george_cv.review import import_decisions, write_sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sheet", "import"))
    parser.add_argument("mode", choices=("pairs", "labels"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument("--version")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    if args.action == "sheet":
        print("Review items:", write_sheet(args.root, manifest, args.output, args.mode,
                                           args.version, args.offset, args.limit))
    else:
        if not args.decisions:
            parser.error("Import requires --decisions from the owner")
        records = import_decisions(args.root, manifest, args.decisions, args.mode)
        write_json(args.output, records)
        print("Owner decisions imported:", len(records))


if __name__ == "__main__":
    main()
