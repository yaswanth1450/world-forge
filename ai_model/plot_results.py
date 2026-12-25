import csv
import os
from collections import defaultdict
import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise ImportError("Install matplotlib first: pip install matplotlib")


CSV_PATH = "ablation_results.csv"
OUT_DIR = "eval_plots"


def load_results(csv_path: str = CSV_PATH):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python test_smoke.py` first."
        )
    with open(csv_path, mode="r", newline="") as f:
        return list(csv.DictReader(f))


def plot_latency_and_fps(rows):
    names = [r["experiment"] for r in rows]
    p50 = [float(r["p50_ms"]) for r in rows]
    p95 = [float(r["p95_ms"]) for r in rows]
    fps = [float(r["fps"]) for r in rows]

    x = np.arange(len(names))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Latency bar chart (p50 vs p95)
    ax1.bar(x - width / 2, p50, width, label="p50 (ms)")
    ax1.bar(x + width / 2, p95, width, label="p95 (ms)")
    ax1.set_title("Per-Frame Latency (Lower is Better)")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # FPS bar chart
    ax2.bar(x, fps, color="teal", alpha=0.85)
    ax2.set_title("Throughput FPS (Higher is Better)")
    ax2.set_ylabel("Frames Per Second (FPS)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "latency_and_fps.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Saved] {out_path}")


def plot_drift_curves(rows):
    checkpoints = [1, 10, 20, 30]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for r in rows:
        label = r["experiment"]
        psnr_vals = [
            float(r[f"psnr_f{cp}"]) for cp in checkpoints if f"psnr_f{cp}" in r and r[f"psnr_f{cp}"]
        ]
        ssim_vals = [
            float(r[f"ssim_f{cp}"]) for cp in checkpoints if f"ssim_f{cp}" in r and r[f"ssim_f{cp}"]
        ]
        if len(psnr_vals) == len(checkpoints):
            ax1.plot(checkpoints, psnr_vals, marker="o", label=label)
        if len(ssim_vals) == len(checkpoints):
            ax2.plot(checkpoints, ssim_vals, marker="o", label=label)

    ax1.set_title("Autoregressive Drift: PSNR Over Horizon")
    ax1.set_xlabel("Frame Number")
    ax1.set_ylabel("PSNR (dB)")
    ax1.legend(fontsize=7)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.set_title("Autoregressive Drift: SSIM Over Horizon")
    ax2.set_xlabel("Frame Number")
    ax2.set_ylabel("SSIM")
    ax2.legend(fontsize=7)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "drift_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Saved] {out_path}")


def print_summary_table(rows):
    print("\n=== WorldForge Evaluation Summary ===")
    print(f"{'Experiment':<24} {'FPS':>7} {'p95(ms)':>9} {'VRAM(MB)':>9} {'Ctrl':>6}")
    print("-" * 60)
    for r in rows:
        print(
            f"{r['experiment']:<24} {float(r['fps']):>7.1f} {float(r['p95_ms']):>9.2f} "
            f"{float(r['peak_vram_mb']):>9.1f} {str(r['ctrl_passed']):>6}"
        )


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_results()
    print_summary_table(rows)
    plot_latency_and_fps(rows)
    plot_drift_curves(rows)