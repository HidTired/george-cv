"""Compare immutable evaluation artifacts by model digest and ordered image IDs."""
import argparse
import json

from george_cv.manifest import read_json
from george_cv.reproduction import compare_evaluations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("current")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    results = compare_evaluations(read_json(args.reference), read_json(args.current), args.tolerance)
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(result["passed"] for result in results.values()) else 1)
