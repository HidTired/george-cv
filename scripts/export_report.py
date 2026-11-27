"""Export aggregate metrics and curves without image IDs or per-image scores."""
import argparse
from pathlib import Path

from george_cv.manifest import read_json, write_json
from george_cv.reporting import aggregate_evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, aggregate_evaluation(read_json(args.evaluation)))
