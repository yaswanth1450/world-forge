import time
from typing import Callable, Dict, List
import numpy as np
import torch


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark_rollout(
    step_fn: Callable[[], None],
    device: torch.device,
    warmup: int = 5,
    iters: int = 30,
) -> Dict[str, float]:
    """Times an autoregressive frame generation step and reports p50/p95/p99 + VRAM."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        step_fn()
    _sync(device)

    latencies_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step_fn()
        _sync(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps": round(1000.0 / float(np.mean(arr)), 2),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
    }


def export_torch_trace(step_fn: Callable[[], None], trace_path: str = "worldforge_trace.json"):
    """Runs torch.profiler and writes a trace viewable at ui.perfetto.dev."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(3):
            step_fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    prof.export_chrome_trace(trace_path)
    print(f"[Profiler] Saved trace to {trace_path}")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))