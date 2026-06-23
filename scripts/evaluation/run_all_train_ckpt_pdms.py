#!/usr/bin/env python3
"""Batch-evaluate all checkpoints in a training directory and summarize PDMS scores.

This script iterates over all `.ckpt` files under one training run directory,
runs `run_pdm_score_gpu_v1.py` for each checkpoint, then collects the final
average PDMS score from the generated CSV file.

Outputs are stored under:
  MeanFuser/exp/meanfuser_pdms_my_train/<run_name>_all_ckpt_pdms/

Generated files are refreshed after each checkpoint finishes, so partial results
can be inspected while the batch is still running:
  - per-checkpoint evaluation folder and logs
  - summary CSV:    all_ckpt_pdms_summary.csv
  - summary table:  all_ckpt_pdms_summary.md
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


def _default_workspace() -> Path:
    return Path("/data/zhaomy/code/navsim_workspace")


def _default_train_root(workspace: Path) -> Path:
    return workspace / "MeanFuser" / "exp" / "meanfuser_training" / "meanfuser_training"


def _default_output_root(workspace: Path) -> Path:
    return workspace / "MeanFuser" / "exp" / "meanfuser_pdms_my_train"


def _default_python_exe() -> Path:
    # The evaluation subprocess needs the meanfuser conda env (hydra,
    # pytorch_lightning, etc.). Prefer it so the script works even when launched
    # from the base environment; fall back to the current interpreter otherwise.
    meanfuser_python = Path("/data/zhaomy/conda_env/meanfuser/bin/python")
    if meanfuser_python.exists():
        return meanfuser_python
    return Path(sys.executable)


def _escape_hydra_value(value: str) -> str:
    # Hydra override parser treats '=' specially, so file paths that include '='
    # must be escaped exactly as in existing evaluation scripts.
    return value.replace("=", r"\=")


def _extract_val_loss_from_name(path: Path) -> float:
    m = re.search(r"val_loss=(\d+\.\d+)", path.name)
    if not m:
        return float("inf")
    return float(m.group(1))


def _find_latest_run_dir(train_root: Path) -> Path:
    candidates = [p for p in train_root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No training run directories found under: {train_root}")
    candidates.sort(key=lambda p: p.name)
    return candidates[-1]


@dataclass
class EvalResult:
    ckpt_path: Path
    ckpt_name: str
    ckpt_val_loss: float
    eval_output_dir: Path
    result_csv: Optional[Path]
    average_valid: Optional[bool]
    average_score: Optional[float]
    successful_scenarios: Optional[int]
    failed_scenarios: Optional[int]
    status: str
    error_message: str


def _list_ckpts(train_dir: Path) -> List[Path]:
    ckpts = sorted(train_dir.glob("*.ckpt"), key=lambda p: (_extract_val_loss_from_name(p), p.name))
    return ckpts


def _read_average_row(csv_path: Path) -> tuple[bool, float, int, int]:
    average_valid: Optional[bool] = None
    average_score: Optional[float] = None
    successful = 0
    failed = 0

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for row in rows:
        token = row.get("token", "")
        if token == "average":
            average_valid = row.get("valid", "").strip().lower() == "true"
            average_score = float(row.get("score", "nan"))
        else:
            if row.get("valid", "").strip().lower() == "true":
                successful += 1
            else:
                failed += 1

    if average_valid is None or average_score is None:
        raise ValueError(f"Could not find average row in CSV: {csv_path}")

    return average_valid, average_score, successful, failed


def _find_latest_csv(path: Path) -> Optional[Path]:
    csvs = list(path.glob("*.csv"))
    if not csvs:
        return None
    csvs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return csvs[0]


def _build_eval_command(
    python_exe: Path,
    run_pdm_script: Path,
    ckpt_path: Path,
    eval_output_dir: Path,
    navsim_cache_root: Path,
    split: str,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    precision: str,
    strategy: str,
    devices: int,
    num_nodes: int,
    score_worker: str,
    score_max_workers: int,
    score_use_process_pool: bool,
    cache_name: str,
    agent_config_overrides: List[str],
) -> List[str]:
    escaped_ckpt = _escape_hydra_value(str(ckpt_path))
    escaped_output_dir = _escape_hydra_value(str(eval_output_dir))

    command = [
        str(python_exe),
        str(run_pdm_script),
        "agent=meanfuser_agent",
        f"dataloader.params.batch_size={batch_size}",
        f"dataloader.params.num_workers={num_workers}",
        f"dataloader.params.prefetch_factor={prefetch_factor}",
        f"agent.checkpoint_path={escaped_ckpt}",
        "agent.config.num_proposals=8",
        "agent.config.noise_type=multi_gaussian",
        f"trainer.params.precision={precision}",
        f"trainer.params.strategy={strategy}",
        f"+trainer.params.devices={devices}",
        f"trainer.params.num_nodes={num_nodes}",
        f"output_dir={escaped_output_dir}",
        f"cache_path={navsim_cache_root / cache_name}",
        f"metric_cache_path={navsim_cache_root / f'{split}_v1_metric_cache'}",
        f"train_test_split={split}",
        f"worker={score_worker}",
        f"worker.max_workers={score_max_workers}",
        f"worker.use_process_pool={score_use_process_pool}",
    ]
    command.extend(agent_config_overrides)
    return command


def _write_summary_csv(path: Path, results: Iterable[EvalResult]) -> None:
    fieldnames = [
        "ckpt_name",
        "ckpt_path",
        "ckpt_val_loss",
        "average_score",
        "average_valid",
        "successful_scenarios",
        "failed_scenarios",
        "status",
        "error_message",
        "eval_output_dir",
        "result_csv",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "ckpt_name": r.ckpt_name,
                    "ckpt_path": str(r.ckpt_path),
                    "ckpt_val_loss": "" if r.ckpt_val_loss == float("inf") else f"{r.ckpt_val_loss:.6f}",
                    "average_score": "" if r.average_score is None else f"{r.average_score:.12f}",
                    "average_valid": "" if r.average_valid is None else str(r.average_valid),
                    "successful_scenarios": "" if r.successful_scenarios is None else r.successful_scenarios,
                    "failed_scenarios": "" if r.failed_scenarios is None else r.failed_scenarios,
                    "status": r.status,
                    "error_message": r.error_message,
                    "eval_output_dir": str(r.eval_output_dir),
                    "result_csv": "" if r.result_csv is None else str(r.result_csv),
                }
            )


def _write_summary_md(path: Path, results: List[EvalResult]) -> None:
    lines = []
    lines.append("# All CKPT PDMS Summary")
    lines.append("")
    lines.append("| Rank | CKPT | val_loss | PDMS score | avg_valid | success | failed | status |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|")

    sortable = []
    for r in results:
        score = -1.0 if r.average_score is None else r.average_score
        sortable.append((score, r))
    sortable.sort(key=lambda x: x[0], reverse=True)

    for i, (_, r) in enumerate(sortable, start=1):
        val_loss = "NA" if r.ckpt_val_loss == float("inf") else f"{r.ckpt_val_loss:.4f}"
        pdms = "NA" if r.average_score is None else f"{r.average_score:.6f}"
        avg_valid = "NA" if r.average_valid is None else str(r.average_valid)
        succ = "NA" if r.successful_scenarios is None else str(r.successful_scenarios)
        fail = "NA" if r.failed_scenarios is None else str(r.failed_scenarios)
        lines.append(
            f"| {i} | {r.ckpt_name} | {val_loss} | {pdms} | {avg_valid} | {succ} | {fail} | {r.status} |"
        )

    lines.append("")
    lines.append("## Files")
    lines.append("")
    for r in results:
        lines.append(f"- {r.ckpt_name}: {r.eval_output_dir}")
        if r.result_csv is not None:
            lines.append(f"  - csv: {r.result_csv}")

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_summary_files(summary_csv: Path, summary_md: Path, results: List[EvalResult]) -> None:
    _write_summary_csv(summary_csv, results)
    _write_summary_md(summary_md, results)


def _prepare_env(workspace: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("HYDRA_FULL_ERROR", "1")
    env.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    env.setdefault("NAVSIM_WORKSPACE", str(workspace))
    env.setdefault("NAVSIM_DEVKIT_ROOT", str(workspace / "MeanFuser"))
    env.setdefault("NAVSIM_EXP_ROOT", str(workspace / "MeanFuser" / "exp"))
    env.setdefault("OPENSCENE_DATA_ROOT", "/data/xinyao/navsim_workspace/dataset")
    env.setdefault("NUPLAN_MAPS_ROOT", "/data/xinyao/navsim_workspace/dataset/maps")
    env.setdefault("NAVSIM_CACHE_ROOT", str(workspace / "cache"))
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    # The agent backbone weights are already cached locally; force HuggingFace /
    # transformers into offline mode so each ckpt run does not waste ~20s on a
    # failing network HEAD request + retries before falling back to the local file.
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    # The `navsim` package is not pip-installed; it lives under MeanFuser/. When
    # the eval script is launched via an absolute path, sys.path[0] becomes the
    # script's directory (not the cwd), so `import navsim` fails. Prepend the
    # MeanFuser dir to PYTHONPATH so the subprocess can always import it.
    devkit_root = str(workspace / "MeanFuser")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = devkit_root + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    return env


def _parse_args() -> argparse.Namespace:
    workspace = _default_workspace()
    parser = argparse.ArgumentParser(description="Batch evaluate all training checkpoints with PDMS.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=workspace,
        help="Workspace root (default: /data/zhaomy/code/navsim_workspace)",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=None,
        help="Training run directory that contains .ckpt files. If omitted, uses latest run under exp/meanfuser_training/meanfuser_training.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output root directory. Default: MeanFuser/exp/meanfuser_pdms_my_train",
    )
    parser.add_argument(
        "--python-exe",
        type=Path,
        default=_default_python_exe(),
        help="Python executable used to run evaluation script. "
        "Defaults to the meanfuser conda env python if it exists, otherwise sys.executable.",
    )
    parser.add_argument("--split", default="navtest", choices=["navtest", "navtrain", "trainval", "test"])
    # NOTE: The following defaults are tuned for pure throughput speed-up and do
    # NOT change PDMS numerical results:
    #   - batch-size / num-workers / prefetch-factor / devices / score-max-workers
    #     only affect how fast inference & scoring run, not per-token outputs.
    #   - precision is intentionally kept at "16-mixed" to remain bit-compatible
    #     with previously produced scores. Do NOT switch to bf16/fp32 if you need
    #     to reproduce earlier numbers exactly.
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--precision", default="16-mixed")
    parser.add_argument("--strategy", default="ddp")
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--score-worker", default="single_machine_thread_pool")
    parser.add_argument("--score-max-workers", type=int, default=64)
    parser.add_argument("--cache-name", default="traintest_v1_agent_future_cache")
    parser.add_argument(
        "--agent-config-override",
        action="append",
        default=[],
        help="Extra Hydra override passed to each evaluation command, e.g. +agent.config.use_m2a=True. "
        "May be specified multiple times.",
    )
    # PDM scoring is CPU-bound pure-Python work. The default ThreadPoolExecutor is
    # GIL-bound (only ~1-2 cores used regardless of max_workers), which is the main
    # evaluation bottleneck. Use a ProcessPoolExecutor for true parallelism across
    # the machine's many cores. This does NOT change per-token PDMS results.
    parser.add_argument(
        "--score-thread-pool",
        action="store_true",
        help="Use the GIL-bound ThreadPoolExecutor for scoring instead of the default "
        "ProcessPoolExecutor. Slower; only for debugging.",
    )
    parser.add_argument(
        "--max-ckpts",
        type=int,
        default=0,
        help="Evaluate at most N checkpoints (0 means all).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip checkpoints that already have a CSV in their eval output folder.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    workspace = args.workspace.resolve()
    train_root = _default_train_root(workspace)
    output_root = _default_output_root(workspace) if args.output_root is None else args.output_root.resolve()

    if args.train_dir is None:
        train_dir = _find_latest_run_dir(train_root)
    else:
        train_dir = args.train_dir.resolve()

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    ckpts = _list_ckpts(train_dir)
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found in: {train_dir}")

    if args.max_ckpts > 0:
        ckpts = ckpts[: args.max_ckpts]

    run_pdm_script = workspace / "MeanFuser" / "navsim" / "planning" / "script" / "run_pdm_score_gpu_v1.py"
    if not run_pdm_script.is_file():
        raise FileNotFoundError(f"Evaluation script not found: {run_pdm_script}")

    env = _prepare_env(workspace)
    navsim_cache_root = Path(env["NAVSIM_CACHE_ROOT"])

    batch_name = f"{train_dir.name}_all_ckpt_pdms"
    batch_output_root = output_root / batch_name
    batch_output_root.mkdir(parents=True, exist_ok=True)
    summary_csv = batch_output_root / "all_ckpt_pdms_summary.csv"
    summary_md = batch_output_root / "all_ckpt_pdms_summary.md"

    print("=" * 100)
    print(f"Train dir:   {train_dir}")
    print(f"CKPT count:  {len(ckpts)}")
    print(f"Output root: {batch_output_root}")
    print(f"Python exe:  {args.python_exe}")
    print("=" * 100)

    results: List[EvalResult] = []
    _write_summary_files(summary_csv, summary_md, results)

    def record_result(result: EvalResult) -> None:
        results.append(result)
        _write_summary_files(summary_csv, summary_md, results)

    for idx, ckpt in enumerate(ckpts, start=1):
        ckpt_stem = ckpt.stem
        ckpt_val_loss = _extract_val_loss_from_name(ckpt)
        eval_output_dir = batch_output_root / ckpt_stem
        eval_output_dir.mkdir(parents=True, exist_ok=True)

        existing_csv = _find_latest_csv(eval_output_dir)
        if args.skip_existing and existing_csv is not None:
            try:
                avg_valid, avg_score, succ, fail = _read_average_row(existing_csv)
                record_result(
                    EvalResult(
                        ckpt_path=ckpt,
                        ckpt_name=ckpt.name,
                        ckpt_val_loss=ckpt_val_loss,
                        eval_output_dir=eval_output_dir,
                        result_csv=existing_csv,
                        average_valid=avg_valid,
                        average_score=avg_score,
                        successful_scenarios=succ,
                        failed_scenarios=fail,
                        status="skipped_existing",
                        error_message="",
                    )
                )
                print(f"[{idx}/{len(ckpts)}] SKIP existing: {ckpt.name} -> score={avg_score:.6f}")
                continue
            except Exception as exc:
                print(f"[{idx}/{len(ckpts)}] Existing CSV parse failed for {ckpt.name}: {exc}. Re-running.")

        cmd = _build_eval_command(
            python_exe=args.python_exe,
            run_pdm_script=run_pdm_script,
            ckpt_path=ckpt,
            eval_output_dir=eval_output_dir,
            navsim_cache_root=navsim_cache_root,
            split=args.split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            precision=args.precision,
            strategy=args.strategy,
            devices=args.devices,
            num_nodes=args.num_nodes,
            score_worker=args.score_worker,
            score_max_workers=args.score_max_workers,
            score_use_process_pool=not args.score_thread_pool,
            cache_name=args.cache_name,
            agent_config_overrides=args.agent_config_override,
        )

        start = dt.datetime.now()
        log_file = eval_output_dir / f"run_{start.strftime('%Y%m%d_%H%M%S')}.log"

        print(f"[{idx}/{len(ckpts)}] RUN {ckpt.name}")
        print(f"  output_dir: {eval_output_dir}")

        proc = subprocess.run(
            cmd,
            cwd=str(workspace / "MeanFuser"),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        log_file.write_text(proc.stdout, encoding="utf-8")

        newest_csv = _find_latest_csv(eval_output_dir)

        if proc.returncode != 0:
            record_result(
                EvalResult(
                    ckpt_path=ckpt,
                    ckpt_name=ckpt.name,
                    ckpt_val_loss=ckpt_val_loss,
                    eval_output_dir=eval_output_dir,
                    result_csv=newest_csv,
                    average_valid=None,
                    average_score=None,
                    successful_scenarios=None,
                    failed_scenarios=None,
                    status="failed",
                    error_message=f"return_code={proc.returncode}, log={log_file}",
                )
            )
            print(f"  FAILED return_code={proc.returncode}, log={log_file}")
            continue

        if newest_csv is None:
            record_result(
                EvalResult(
                    ckpt_path=ckpt,
                    ckpt_name=ckpt.name,
                    ckpt_val_loss=ckpt_val_loss,
                    eval_output_dir=eval_output_dir,
                    result_csv=None,
                    average_valid=None,
                    average_score=None,
                    successful_scenarios=None,
                    failed_scenarios=None,
                    status="no_csv",
                    error_message=f"No CSV found after success return. log={log_file}",
                )
            )
            print(f"  WARNING no CSV found, log={log_file}")
            continue

        try:
            avg_valid, avg_score, succ, fail = _read_average_row(newest_csv)
            record_result(
                EvalResult(
                    ckpt_path=ckpt,
                    ckpt_name=ckpt.name,
                    ckpt_val_loss=ckpt_val_loss,
                    eval_output_dir=eval_output_dir,
                    result_csv=newest_csv,
                    average_valid=avg_valid,
                    average_score=avg_score,
                    successful_scenarios=succ,
                    failed_scenarios=fail,
                    status="ok",
                    error_message="",
                )
            )
            elapsed = dt.datetime.now() - start
            print(
                f"  DONE score={avg_score:.6f}, avg_valid={avg_valid}, "
                f"success={succ}, failed={fail}, elapsed={elapsed}"
            )
        except Exception as exc:
            record_result(
                EvalResult(
                    ckpt_path=ckpt,
                    ckpt_name=ckpt.name,
                    ckpt_val_loss=ckpt_val_loss,
                    eval_output_dir=eval_output_dir,
                    result_csv=newest_csv,
                    average_valid=None,
                    average_score=None,
                    successful_scenarios=None,
                    failed_scenarios=None,
                    status="parse_failed",
                    error_message=f"{exc}; log={log_file}",
                )
            )
            print(f"  WARNING parse failed: {exc}")

    _write_summary_files(summary_csv, summary_md, results)

    ok_scores = [r.average_score for r in results if r.status in {"ok", "skipped_existing"} and r.average_score is not None]
    print("\n" + "=" * 100)
    print(f"Summary CSV: {summary_csv}")
    print(f"Summary MD:  {summary_md}")
    print(f"Total ckpts: {len(results)}")
    print(f"OK scores:   {len(ok_scores)}")
    if ok_scores:
        print(f"Best score:  {max(ok_scores):.6f}")
    print("=" * 100)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
