"""Validate frame/action alignment for a VPT sample."""

import argparse
import json
from pathlib import Path

from worldforge.alignment import validate_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate VPT video and JSONL frame/action alignment."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw/vpt/sample.mp4"),
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=Path("data/raw/vpt/sample.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/vpt/alignment-report.json"),
    )
    args = parser.parse_args()

    report = validate_files(args.video, args.jsonl)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved: {args.output}")


if __name__ == "__main__":
    main()
