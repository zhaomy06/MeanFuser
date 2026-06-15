#!/usr/bin/env python3
"""Benchmark MeanFuser end-to-end inference speed (latency / FPS).

The configuration is aligned with the paper / official evaluation setup:
  - one-step generation        : num_sample_steps = 1  (NFE = 1)
  - multi-modal proposals      : num_proposals    = 8
  - noise type                 : multi_gaussian
  - single GPU, eval mode, no_grad

It measures the full agent forward path
    MeanfuserModel.forward = encoder (ResNet + TF decoder)
                             -> MeanFlowHead.sample (one-step)
                             -> ARM refinement
using synthetic inputs whose shapes match the real feature builders, so the
result is independent of any dataset / cache and reproduces the per-frame
latency a planner would see online.

Example:
    python benchmark_inference_speed.py \
        --device cuda --batch-size 1 --warmup 30 --iters 300

    # measure a few batch sizes at once
    python benchmark_inference_speed.py --batch-sizes 1 2 4 8
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Dict, List, Optional

import torch

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel


def _build_dummy_inputs(
    batch_size: int, device: torch.device, dtype: torch.dtype
) -> tuple[Dict[str, object], Dict[str, torch.Tensor]]:
    """Create synthetic features/targets matching the real builder shapes."""
    # camera_feature: list[len 1] of [B, 3, 256, 1024]
    # status_feature: list[len 1] of [B, 8]
    features: Dict[str, object] = {
        "camera_feature": [torch.randn(batch_size, 3, 256, 1024, device=device, dtype=dtype)],
        "status_feature": [torch.randn(batch_size, 8, device=device, dtype=dtype)],
    }
    # sample() only uses targets["trajectory"] for its shape, not its values.
    targets: Dict[str, torch.Tensor] = {
        "trajectory": torch.zeros(batch_size, 8, 3, device=device, dtype=dtype),
    }
    return features, targets


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(
    model: MeanfuserModel,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    use_amp: bool,
) -> Dict[str, float]:
    features, targets = _build_dummy_inputs(batch_size, device, dtype)

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.float16)
        if use_amp
        else torch.autocast(device_type=device.type, enabled=False)
    )

    # Warmup (lets cudnn autotune and CUDA graphs / caches settle).
    with torch.no_grad(), autocast_ctx:
        for _ in range(warmup):
            model(features, targets)
    _sync(device)

    latencies_ms: List[float] = []
    with torch.no_grad(), autocast_ctx:
        for _ in range(iters):
            _sync(device)
            start = time.perf_counter()
            model(features, targets)
            _sync(device)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    latencies_ms.sort()
    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    std_ms = statistics.pstdev(latencies_ms)
    p90_ms = latencies_ms[int(0.90 * (len(latencies_ms) - 1))]
    p99_ms = latencies_ms[int(0.99 * (len(latencies_ms) - 1))]

    return {
        "batch_size": batch_size,
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "std_ms": std_ms,
        "p90_ms": p90_ms,
        "p99_ms": p99_ms,
        "fps_per_frame": 1000.0 / (mean_ms / batch_size),  # throughput (frames/s)
        "fps_per_batch": 1000.0 / mean_ms,  # batched calls/s
    }


def _make_config(args: argparse.Namespace) -> MeanfuserConfig:
    config = MeanfuserConfig()
    # --- paper-aligned inference settings ---
    config.num_sample_steps = args.sample_steps  # 1 -> NFE = 1
    config.num_proposals = args.num_proposals  # 8
    config.noise_type = args.noise_type  # multi_gaussian
    if args.mean_std_path is not None:
        config.navtrain_mean_std_path = args.mean_std_path
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda", help="cuda | cuda:0 | cpu")
    parser.add_argument("--batch-size", type=int, default=1, help="single value (ignored if --batch-sizes given)")
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=None, help="measure multiple batch sizes")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--num-proposals", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=1, help="NFE; paper uses 1")
    parser.add_argument("--noise-type", default="multi_gaussian")
    parser.add_argument("--mean-std-path", default=None, help="override navtrain_mean_std_path (.pkl)")
    parser.add_argument("--ckpt", default=None, help="optional checkpoint; speed is weight-independent")
    parser.add_argument("--amp", action="store_true", help="use fp16 autocast")
    parser.add_argument("--cudnn-benchmark", action="store_true", help="enable cudnn autotuner (fixed input size)")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU (results not representative).")
        args.device = "cpu"
    device = torch.device(args.device)
    dtype = torch.float32

    if args.cudnn_benchmark and device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    config = _make_config(args)
    model = MeanfuserModel(config).to(device).eval()

    if args.ckpt is not None:
        state = torch.load(args.ckpt, map_location="cpu")
        state_dict = state.get("state_dict", state)
        cleaned = {k.replace("agent.meanfuser_model.", "").replace("agent.", ""): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        print(f"[INFO] loaded ckpt: missing={len(missing)} unexpected={len(unexpected)}")

    n_params = sum(p.numel() for p in model.parameters())

    print("=" * 72)
    print("MeanFuser inference speed benchmark (paper-aligned)")
    print(f"  device           : {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print(f"  dtype            : {'fp16(autocast)' if args.amp else 'fp32'}")
    print(f"  num_sample_steps : {config.num_sample_steps}  (NFE = {config.num_sample_steps})")
    print(f"  num_proposals    : {config.num_proposals}")
    print(f"  noise_type       : {config.noise_type}")
    print(f"  params           : {n_params/1e6:.2f} M")
    print(f"  warmup / iters   : {args.warmup} / {args.iters}")
    print("=" * 72)

    batch_sizes = args.batch_sizes if args.batch_sizes else [args.batch_size]

    header = f"{'BS':>4} | {'mean(ms)':>9} {'median':>8} {'std':>7} {'p90':>7} {'p99':>7} | {'FPS/frame':>10} {'FPS/call':>9}"
    print(header)
    print("-" * len(header))
    for bs in batch_sizes:
        r = benchmark(model, bs, device, dtype, args.warmup, args.iters, args.amp)
        print(
            f"{r['batch_size']:>4} | {r['mean_ms']:>9.3f} {r['median_ms']:>8.3f} "
            f"{r['std_ms']:>7.3f} {r['p90_ms']:>7.3f} {r['p99_ms']:>7.3f} | "
            f"{r['fps_per_frame']:>10.1f} {r['fps_per_batch']:>9.1f}"
        )

    print("-" * len(header))
    print("FPS/frame = throughput (frames per second). For real-time planning use BS=1 mean(ms).")


if __name__ == "__main__":
    main()
