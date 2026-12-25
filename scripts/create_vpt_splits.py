#!/usr/bin/env python3
"""Create reproducible, leakage-free episode-level VPT splits."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path("data/processed/vpt/manifest.json")
DEFAULT_OUTPUT = Path("data/processed/vpt/splits.json")
FIXED_ASSIGNMENTS = {
    "10xx__chunk-000__episode_000001": "train",
    "10xx__chunk-000__episode_000000": "validation",
}


def episode_id(item: dict[str, Any]) -> str:
    value = item.get("id")
    if isinstance(value, str) and value:
        return value
    group, chunk, name = item.get("group"), item.get("chunk"), item.get("episode")
    if not all(isinstance(x, str) and x for x in (group, chunk, name)):
        raise ValueError("Episode needs a composite id or group/chunk/episode fields")
    return f"{group}__{chunk}__{name}"


def validate_disjoint_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    seen: dict[str, str] = {}
    for split_name, rows in splits.items():
        for row in rows:
            eid = episode_id(row)
            if eid in seen:
                raise ValueError(
                    f"Episode leakage: {eid} appears in {seen[eid]} and {split_name}"
                )
            seen[eid] = split_name


def create_splits(
    episodes: list[dict[str, Any]],
    seed: int = 18,
    fixed_assignments: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Manifest has no episodes")
    if len(episodes) != 22:
        raise ValueError(f"Expected 22 VPT episodes, got {len(episodes)}")

    by_id: dict[str, dict[str, Any]] = {}
    for item in episodes:
        identifier = episode_id(item)
        if identifier in by_id:
            raise ValueError(f"duplicate composite episode ID: {identifier}")
        by_id[identifier] = item

    fixed = FIXED_ASSIGNMENTS if fixed_assignments is None else fixed_assignments
    if not set(fixed).issubset(by_id):
        raise ValueError("Fixed assignments reference missing manifest IDs")
    if any(value not in {"train", "validation", "test"} for value in fixed.values()):
        raise ValueError("Fixed assignments must use train, validation, or test")

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [], "validation": [], "test": []
    }
    for identifier, split_name in fixed.items():
        splits[split_name].append(by_id[identifier])

    remaining = [item for identifier, item in by_id.items() if identifier not in fixed]
    random.Random(seed).shuffle(remaining)

    capacities = {
        "train": 18 - len(splits["train"]),
        "validation": 2 - len(splits["validation"]),
        "test": 2 - len(splits["test"]),
    }
    if any(count < 0 for count in capacities.values()):
        raise ValueError("Fixed assignments are incompatible with 18/2/2 split counts")
    if sum(capacities.values()) != len(remaining):
        raise ValueError("Fixed assignments are incompatible with 18/2/2 split counts")

    offset = 0
    for name in ("train", "validation", "test"):
        count = capacities[name]
        splits[name].extend(remaining[offset:offset + count])
        offset += count

    validate_disjoint_splits(splits)
    flattened = [episode_id(row) for rows in splits.values() for row in rows]
    if len(flattened) != len(by_id) or set(flattened) != set(by_id):
        raise RuntimeError("Splits do not exactly cover manifest IDs")

    for rows in splits.values():
        rows.sort(key=episode_id)

    return {
        "seed": seed,
        "strategy": "deterministic episode-level shuffle with fixed existing latent assignments",
        "total_episodes": len(episodes),
        "counts": {name: len(rows) for name, rows in splits.items()},
        "fixed_assignments": fixed,
        "splits": {
            name: [
                {
                    "id": episode_id(item),
                    "group": item["group"],
                    "chunk": item["chunk"],
                    "episode": item["episode"],
                }
                for item in rows
            ]
            for name, rows in splits.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=18)
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("episodes"), list):
        raise ValueError("Manifest must contain an episodes list")

    result = create_splits(manifest["episodes"], seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"Splits saved: {args.output}")
    print(f"Total episodes: {result['total_episodes']}")
    print(f"Counts: {result['counts']}")
    print(f"Fixed assignments: {result['fixed_assignments']}")
    print("Leakage check: PASS")


if __name__ == "__main__":
    main()
