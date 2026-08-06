#!/usr/bin/env python3
"""Benchmark score-only PDMS settings from fixed prediction pickles."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def _default_workspace() -> Path:
    return Path("/data/zhaomy/code/navsim_workspace")


def _default_python_exe() -> Path:
    meanfuser_python = Path("/data/zhaomy/conda_env/meanfuser/bin/python")
    if meanfuser_python.exists():
        return meanfuser_python
    return Path(sys.executable)


def _escape_hydra_value(value: str) -> str:
    return value.replace("=", r"\=")


def _extract_val_loss_from_name(path: Path) -> float:
    match = re.search(r"val_loss=(\d+\.\d+)", path.name)
    if not match:
        return float("inf")
    return float(match.group(1))


def _prepare_env(workspace: Path, tokens_per_chunk: int) -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("HYDRA_FULL_ERROR", "1")
    env.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    env.setdefault("NAVSIM_WORKSPACE", str(workspace))
    env.setdefault("NAVSIM_DEVKIT_ROOT", str(workspace / "MeanFuser"))
    env.setdefault("NAVSIM_EXP_ROOT", str(workspace / "MeanFuser" / "exp"))
    env.setdefault("OPENSCENE_DATA_ROOT", "/data/xinyao/navsim_workspace/dataset")
    env.setdefault("NUPLAN_MAPS_ROOT", "/data/xinyao/navsim_workspace/dataset/maps")
    env.setdefault("NAVSIM_CACHE_ROOT", str(workspace / "cache"))
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PDM_SCORE_TOKENS_PER_CHUNK"] = str(tokens_per_chunk)
    env["PDM_SCORE_LOG_EVERY"] = "0"
    env["PDM_SCORE_SORT_BEFORE_AVERAGE"] = "1"
    devkit_root = str(workspace / "MeanFuser")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = devkit_root + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    return env


def _read_average_row(csv_path: Path) -> tuple[bool, float, int, int]:
    average_valid: Optional[bool] = None
    average_score: Optional[float] = None
    successful = 0
    failed = 0
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row.get("token", "") == "average":
            average_valid = row.get("valid", "").strip().lower() == "true"
            average_score = float(row.get("score", "nan"))
        elif row.get("valid", "").strip().lower() == "true":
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


@dataclass(frozen=True)
class FixedJob:
    exp_name: str
    ckpt_path: Path
    prediction_pkl: Path
    overrides: List[str]


@dataclass(frozen=True)
class ConfigSpec:
    tag: str
    score_concurrency: int
    score_max_workers: int
    tokens_per_chunk: int


@dataclass
class ProcState:
    job: FixedJob
    proc: subprocess.Popen[str]
    log_file: Path
    output_dir: Path
    start_time: dt.datetime


@dataclass
class ScoreResult:
    config_tag: str
    exp_name: str
    ckpt_name: str
    score_seconds: Optional[float]
    average_score: Optional[float]
    average_valid: Optional[bool]
    successful_scenarios: Optional[int]
    failed_scenarios: Optional[int]
    status: str
    error_message: str
    result_csv: Optional[Path]


def _build_cmd(args: argparse.Namespace, config: ConfigSpec, job: FixedJob, output_dir: Path) -> List[str]:
    workspace = args.workspace.resolve()
    run_pdm_script = workspace / "MeanFuser" / "navsim" / "planning" / "script" / "run_pdm_score_gpu_v1.py"
    command = [
        str(args.python_exe),
        str(run_pdm_script),
        "agent=meanfuser_agent",
        "+pipeline_mode=score_only",
        f"+prediction_pkl_path={_escape_hydra_value(str(job.prediction_pkl))}",
        f"dataloader.params.batch_size={args.batch_size}",
        f"dataloader.params.num_workers={args.num_workers}",
        f"dataloader.params.prefetch_factor={args.prefetch_factor}",
        f"agent.checkpoint_path={_escape_hydra_value(str(job.ckpt_path))}",
        "agent.config.num_proposals=8",
        "agent.config.noise_type=multi_gaussian",
        f"trainer.params.precision={args.precision}",
        f"trainer.params.strategy={args.strategy}",
        f"+trainer.params.devices={args.devices}",
        f"trainer.params.num_nodes={args.num_nodes}",
        f"output_dir={_escape_hydra_value(str(output_dir))}",
        f"cache_path={workspace / 'cache' / args.cache_name}",
        f"metric_cache_path={workspace / 'cache' / f'{args.split}_v1_metric_cache'}",
        f"train_test_split={args.split}",
        f"worker={args.score_worker}",
        f"worker.max_workers={config.score_max_workers}",
        "worker.use_process_pool=True",
    ]
    command.extend(job.overrides)
    return command


def _start_process(cmd: List[str], cwd: Path, env: Dict[str, str], log_file: Path, output_dir: Path, job: FixedJob) -> ProcState:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    handle = log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
    proc._meanfuser_log_handle = handle  # type: ignore[attr-defined]
    return ProcState(job=job, proc=proc, log_file=log_file, output_dir=output_dir, start_time=dt.datetime.now())


def _finish_process(state: ProcState) -> tuple[int, float]:
    rc = state.proc.wait()
    handle = getattr(state.proc, "_meanfuser_log_handle", None)
    if handle is not None:
        handle.close()
    return rc, (dt.datetime.now() - state.start_time).total_seconds()


def _write_summary(path: Path, results: List[ScoreResult]) -> None:
    fieldnames = [
        "config_tag",
        "exp_name",
        "ckpt_name",
        "score_seconds",
        "average_score",
        "average_valid",
        "successful_scenarios",
        "failed_scenarios",
        "status",
        "error_message",
        "result_csv",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "config_tag": result.config_tag,
                    "exp_name": result.exp_name,
                    "ckpt_name": result.ckpt_name,
                    "score_seconds": "" if result.score_seconds is None else f"{result.score_seconds:.3f}",
                    "average_score": "" if result.average_score is None else f"{result.average_score:.12f}",
                    "average_valid": "" if result.average_valid is None else str(result.average_valid),
                    "successful_scenarios": "" if result.successful_scenarios is None else result.successful_scenarios,
                    "failed_scenarios": "" if result.failed_scenarios is None else result.failed_scenarios,
                    "status": result.status,
                    "error_message": result.error_message,
                    "result_csv": "" if result.result_csv is None else str(result.result_csv),
                }
            )


def _run_config(args: argparse.Namespace, config: ConfigSpec, jobs: List[FixedJob], all_results: List[ScoreResult]) -> int:
    workspace = args.workspace.resolve()
    repo_root = workspace / "MeanFuser"
    output_root = args.output_root / config.tag
    log_root = args.log_root / config.tag
    env = _prepare_env(workspace, config.tokens_per_chunk)
    pending = list(jobs)
    active: List[ProcState] = []
    started = dt.datetime.now()
    summary_path = args.output_root / "fixed_pkl_score_summary.csv"
    rc_total = 0

    while pending or active:
        while pending and len(active) < config.score_concurrency:
            job = pending.pop(0)
            output_dir = output_root / f"{job.exp_name}_all_ckpt_pdms" / job.ckpt_path.stem
            log_file = log_root / job.exp_name / f"{job.ckpt_path.stem}.score.log"
            cmd = _build_cmd(args, config, job, output_dir)
            active.append(_start_process(cmd, repo_root, env, log_file, output_dir, job))
            print(f"[{config.tag}] SCORE start {job.exp_name} {job.ckpt_path.name}", flush=True)

        progressed = False
        for state in list(active):
            if state.proc.poll() is None:
                continue
            rc, elapsed = _finish_process(state)
            active.remove(state)
            progressed = True
            csv_path = _find_latest_csv(state.output_dir)
            if rc != 0 or csv_path is None:
                rc_total = 1
                all_results.append(
                    ScoreResult(
                        config_tag=config.tag,
                        exp_name=state.job.exp_name,
                        ckpt_name=state.job.ckpt_path.name,
                        score_seconds=elapsed,
                        average_score=None,
                        average_valid=None,
                        successful_scenarios=None,
                        failed_scenarios=None,
                        status="failed",
                        error_message=f"return_code={rc}, log={state.log_file}",
                        result_csv=csv_path,
                    )
                )
                print(f"[{config.tag}] SCORE failed {state.job.exp_name} {state.job.ckpt_path.name}", flush=True)
            else:
                try:
                    avg_valid, avg_score, succ, fail = _read_average_row(csv_path)
                    status = "ok" if avg_valid and succ == args.expected_scenarios and fail == 0 else "quality_failed"
                    if status != "ok":
                        rc_total = 1
                    all_results.append(
                        ScoreResult(
                            config_tag=config.tag,
                            exp_name=state.job.exp_name,
                            ckpt_name=state.job.ckpt_path.name,
                            score_seconds=elapsed,
                            average_score=avg_score,
                            average_valid=avg_valid,
                            successful_scenarios=succ,
                            failed_scenarios=fail,
                            status=status,
                            error_message="",
                            result_csv=csv_path,
                        )
                    )
                    print(
                        f"[{config.tag}] SCORE done {state.job.exp_name} {state.job.ckpt_path.name} "
                        f"score={avg_score:.6f} valid={avg_valid} success={succ} failed={fail} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    rc_total = 1
                    all_results.append(
                        ScoreResult(
                            config_tag=config.tag,
                            exp_name=state.job.exp_name,
                            ckpt_name=state.job.ckpt_path.name,
                            score_seconds=elapsed,
                            average_score=None,
                            average_valid=None,
                            successful_scenarios=None,
                            failed_scenarios=None,
                            status="parse_failed",
                            error_message=str(exc),
                            result_csv=csv_path,
                        )
                    )

        if progressed:
            _write_summary(summary_path, all_results)
        if active:
            time.sleep(args.poll_interval)

    elapsed = (dt.datetime.now() - started).total_seconds()
    print(f"[{config.tag}] finished elapsed={elapsed:.1f}s", flush=True)
    _write_summary(summary_path, all_results)
    return rc_total


def _parse_config_specs(specs: List[str]) -> List[ConfigSpec]:
    configs: List[ConfigSpec] = []
    for spec in specs:
        parts: Dict[str, str] = {}
        for item in spec.split(","):
            key, value = item.split("=", 1)
            parts[key.strip()] = value.strip()
        score_concurrency = int(parts["score_concurrency"])
        score_max_workers = int(parts["workers"])
        tokens_per_chunk = int(parts["chunk"])
        tag = parts.get("tag", f"sc{score_concurrency}_w{score_max_workers}_chunk{tokens_per_chunk}")
        configs.append(ConfigSpec(tag, score_concurrency, score_max_workers, tokens_per_chunk))
    return configs


def _build_jobs(args: argparse.Namespace) -> List[FixedJob]:
    repo_root = args.workspace / "MeanFuser"
    prediction_root = args.prediction_root
    baseline_overrides = [
        "+agent.config.score_loss_weight=2.0",
        "+agent.config.use_row_wise_interaction=False",
        "+agent.config.use_col_wise_interaction=False",
        "+agent.config.row_col_interaction_layers=1",
        "+agent.config.agent_trajectory_weight=0.2",
        "+agent.config.use_independent_agent_branch=True",
        "+agent.config.agent_aux_layers=3",
        "+agent.config.agent_detach_memory=True",
        "+agent.config.use_m2a=False",
    ]
    row_only_overrides = [
        "+agent.config.score_loss_weight=2.0",
        "+agent.config.use_row_wise_interaction=True",
        "+agent.config.use_col_wise_interaction=False",
        "+agent.config.row_col_interaction_layers=1",
        "+agent.config.agent_trajectory_weight=0.2",
        "+agent.config.use_independent_agent_branch=True",
        "+agent.config.agent_aux_layers=3",
        "+agent.config.agent_detach_memory=True",
        "+agent.config.use_m2a=False",
    ]
    specs = [
        ("no_arm_no_rowcol_baseline", baseline_overrides),
        ("no_arm_row_only", row_only_overrides),
    ]
    jobs: List[FixedJob] = []
    for exp_name, overrides in specs:
        train_dir = repo_root / "exp" / "meanfuser_training" / exp_name
        pkl_dir = prediction_root / f"{exp_name}_all_ckpt_pdms"
        for pkl in sorted(pkl_dir.glob("*.pkl"), key=lambda p: (_extract_val_loss_from_name(p), p.name)):
            ckpt = train_dir / f"{pkl.stem}.ckpt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint for fixed pkl: {ckpt}")
            jobs.append(FixedJob(exp_name=exp_name, ckpt_path=ckpt, prediction_pkl=pkl, overrides=overrides))
    if not jobs:
        raise FileNotFoundError(f"No prediction pickles found under: {prediction_root}")
    return jobs


def _parse_args() -> argparse.Namespace:
    workspace = _default_workspace()
    repo_root = workspace / "MeanFuser"
    parser = argparse.ArgumentParser(description="Benchmark score-only PDMS from fixed prediction pickles.")
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--python-exe", type=Path, default=_default_python_exe())
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=repo_root / "exp" / "meanfuser_pdms_pipeline_benchmark" / "no_arm_dual_eval" / "sc2_w96_chunk32",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "exp" / "meanfuser_pdms_scoreonly_benchmark" / "fixed_sc2_predictions",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=repo_root / "exp" / "train_logs" / "no_arm_pdms_scoreonly_benchmark",
    )
    parser.add_argument("--split", default="navtest", choices=["navtest", "navtrain", "trainval", "test"])
    parser.add_argument("--cache-name", default="traintest_v1_agent_future_cache")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--precision", default="16-mixed")
    parser.add_argument("--strategy", default="ddp")
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--score-worker", default="single_machine_thread_pool")
    parser.add_argument("--expected-scenarios", type=int, default=12146)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--config", action="append", default=None)
    args = parser.parse_args()
    if args.config is None:
        args.config = [
            "tag=sc1_w96_chunk32,score_concurrency=1,workers=96,chunk=32",
            "tag=sc2_w96_chunk32,score_concurrency=2,workers=96,chunk=32",
            "tag=sc3_w96_chunk32,score_concurrency=3,workers=96,chunk=32",
            "tag=sc4_w64_chunk32,score_concurrency=4,workers=64,chunk=32",
            "tag=sc4_w96_chunk32,score_concurrency=4,workers=96,chunk=32",
        ]
    return args


def main() -> int:
    args = _parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.log_root.mkdir(parents=True, exist_ok=True)
    jobs = _build_jobs(args)
    configs = _parse_config_specs(args.config)
    all_results: List[ScoreResult] = []
    rc_total = 0
    for config in configs:
        print("=" * 100, flush=True)
        print(
            f"Running {config.tag}: score_concurrency={config.score_concurrency}, "
            f"workers={config.score_max_workers}, chunk={config.tokens_per_chunk}",
            flush=True,
        )
        rc_total = max(rc_total, _run_config(args, config, jobs, all_results))
    return rc_total


if __name__ == "__main__":
    raise SystemExit(main())