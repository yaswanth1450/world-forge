#!/usr/bin/env python3
"""Resumably encode VPT episodes into composite-ID latent folders."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from worldforge.vae import WanVAEEncoder

def episode_id(item: dict[str, Any]) -> str:
    return f"{item['group']}__{item['chunk']}__{item['episode']}"

def inspect_output(directory: Path, expected_source: str) -> dict[str, Any] | None:
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("source_video") != expected_source:
        return None
    files = sorted(directory.glob("latent_*.npy"))
    if not files:
        return None
    shapes: set[tuple[int, ...]] = set()
    total_bytes = 0
    for path in files:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {path}")
        shapes.add(tuple(array.shape))
        total_bytes += path.stat().st_size
    if len(shapes) != 1 or len(files) != metadata.get("latent_frames"):
        raise ValueError(f"Latent shape/count validation failed in {directory}")
    return {"metadata": metadata, "latent_files": len(files),
            "latent_shape": list(next(iter(shapes))), "latent_bytes": total_bytes}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/vpt/manifest.json"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/vpt/splits.json"))
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/vpt/latents"))
    parser.add_argument("--log", type=Path, default=Path("data/processed/vpt/encoding_log.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("data/processed/vpt/encoding_summary.json"))
    parser.add_argument("--split", choices=("train", "validation", "test"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_data = json.loads(args.splits.read_text(encoding="utf-8"))
    split_by_id = {row["id"]: name for name, rows in split_data["splits"].items() for row in rows}
    items = manifest.get("episodes")
    if not isinstance(items, list) or not items:
        raise ValueError("Manifest must contain a non-empty episodes list")
    ids = [episode_id(item) for item in items]
    if len(ids) != len(set(ids)) or set(ids) != set(split_by_id):
        raise ValueError("Manifest and split IDs do not match exactly")
    selected = [item for item in items if args.split is None or split_by_id[episode_id(item)] == args.split]
    args.latent_root.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for item in selected:
        eid, source = episode_id(item), item["video"]
        output, legacy = args.latent_root / eid, args.latent_root / item["episode"]
        found = False
        for candidate in (output, legacy):
            if candidate.exists():
                try:
                    checked = inspect_output(candidate, source)
                    if checked is None:
                        raise ValueError(f"Source metadata mismatch or incomplete output: {candidate}")
                    records[eid] = {
                        "id": eid, "split": split_by_id[eid], "status": "skipped_verified",
                        "source_frames": checked["metadata"].get("source_frames"),
                        "latent_frames": checked["metadata"].get("latent_frames"),
                        "latent_shape": checked["latent_shape"],
                        "latent_files": checked["latent_files"],
                        "latent_bytes": checked["latent_bytes"], "output": str(candidate),
                    }
                except Exception as exc:
                    records[eid] = {"id": eid, "split": split_by_id[eid],
                                    "status": "failure", "error": f"{type(exc).__name__}: {exc}"}
                found = True
                break
        if not found:
            pending.append(item)
    def save_summary() -> None:
        args.summary.write_text(json.dumps(list(records.values()), indent=2) + "\n", encoding="utf-8")
    save_summary()
    print(f"Verified/skipped: {sum(r['status'] == 'skipped_verified' for r in records.values())}")
    print(f"Pending: {len(pending)}")
    print(f"Preflight failures: {sum(r['status'] == 'failure' for r in records.values())}")
    if not pending:
        return
    encoder = WanVAEEncoder(device=args.device, precision=args.precision)
    try:
        for index, item in enumerate(pending, 1):
            eid, source = episode_id(item), item["video"]
            video, output = Path(source), args.latent_root / episode_id(item)
            started = time.perf_counter()
            record: dict[str, Any] = {"id": eid, "split": split_by_id[eid], "source_video": source}
            try:
                if not video.is_file():
                    raise FileNotFoundError(video)
                if output.exists():
                    raise FileExistsError(f"Refusing to overwrite {output}")
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                metadata = encoder.encode_video(video, output)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                checked = inspect_output(output, source)
                if checked is None:
                    raise RuntimeError("Completed output failed verification")
                if metadata["source_frames"] != item["frame_count"]:
                    raise ValueError("Decoded frame count differs from manifest")
                record.update({
                    "status": "success", "seconds": round(time.perf_counter() - started, 2),
                    "source_frames": metadata["source_frames"],
                    "latent_frames": metadata["latent_frames"],
                    "latent_shape": checked["latent_shape"],
                    "latent_files": checked["latent_files"],
                    "latent_bytes": checked["latent_bytes"], "all_finite": True,
                    "output": str(output),
                })
                if args.device.startswith("cuda"):
                    record["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
                    record["peak_cuda_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 1024**2, 2)
                print(f"[{index}/{len(pending)}] OK {eid} | {record['source_frames']} frames | {record['seconds']}s", flush=True)
            except Exception as exc:
                record.update({"status": "failure",
                               "seconds": round(time.perf_counter() - started, 2),
                               "error": f"{type(exc).__name__}: {exc}"})
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                print(f"[{index}/{len(pending)}] FAILED {eid}: {exc}", flush=True)
            records[eid] = record
            with args.log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            save_summary()
    finally:
        encoder.close()
    print("\n===== ENCODING SUMMARY =====")
    print("Success:", sum(r["status"] == "success" for r in records.values()))
    print("Skipped verified:", sum(r["status"] == "skipped_verified" for r in records.values()))
    print("Failures:", sum(r["status"] == "failure" for r in records.values()))
    print("Summary:", args.summary)
    print("Log:", args.log)

if __name__ == "__main__":
    main()
