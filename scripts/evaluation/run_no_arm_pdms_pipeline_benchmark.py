#!/usr/bin/env python3
"""Benchmark pipelined no-arm PDMS evaluation without changing predictions.

The pipeline keeps the GPU inference command and CPU PDMS scorer identical to
``run_pdm_score_gpu_v1.py``. It only splits a checkpoint evaluation into:

1. ``pipeline_mode=predict_only`` on a fixed GPU lane.
2. ``pipeline_mode=score_only`` on CPU from the saved prediction pickle.

This lets later checkpoint prediction overlap with earlier checkpoint scoring.
"""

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


def _list_ckpts(train_dir: Path, max_ckpts: int) -> List[Path]:
    ckpts = sorted(train_dir.glob("*.ckpt"), key=lambda p: (_extract_val_loss_from_name(p), p.name))
    if max_ckpts > 0:
        ckpts = ckpts[:max_ckpts]
    return ckpts


def _prepare_env(workspace: Path) -> Dict[str, str]:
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
    env.setdefault("PDM_SCORE_LOG_EVERY", "0")
    env.setdefault("PDM_SCORE_SORT_BEFORE_AVERAGE", "1")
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
class ExperimentSpec:
    name: str
    cuda_devices: str
    train_dir: Path
    overrides: List[str]


@dataclass(frozen=True)
class ConfigSpec:
    tag: str
    score_concurrency: int
    score_max_workers: int
    tokens_per_chunk: int


@dataclass
class JobSpec:
    exp: ExperimentSpec
    ckpt: Path
    ckpt_idx: int
    eval_dir: Path
    prediction_pkl: Path


@dataclass
class ProcState:
    kind: str
    job: JobSpec
    proc: subprocess.Popen[str]
    log_file: Path
    start_time: dt.datetime


@dataclass
class ScoreResult:
    exp_name: str
    ckpt_name: str
    ckpt_val_loss: float
    predict_seconds: Optional[float]
    score_seconds: Optional[float]
    average_score: Optional[float]
    average_valid: Optional[bool]
    successful_scenarios: Optional[int]
    failed_scenarios: Optional[int]
    prediction_pkl: Path
    result_csv: Optional[Path]
    eval_dir: Path
    status: str
    error_message: str


def _build_common_overrides(
    args: argparse.Namespace,
    run_pdm_script: Path,
    ckpt: Path,
    eval_dir: Path,
    prediction_pkl: Path,
    mode: str,
    score_max_workers: int,
    use_process_pool: bool,
    extra_overrides: Iterable[str],
) -> List[str]:
    command = [
        str(args.python_exe),
        str(run_pdm_script),
        "agent=meanfuser_agent",
        f"+pipeline_mode={mode}",
        f"+prediction_pkl_path={_escape_hydra_value(str(prediction_pkl))}",
        f"dataloader.params.batch_size={args.batch_size}",
        f"dataloader.params.num_workers={args.num_workers}",
        f"dataloader.params.prefetch_factor={args.prefetch_factor}",
        f"agent.checkpoint_path={_escape_hydra_value(str(ckpt))}",
        "agent.config.num_proposals=8",
        "agent.config.noise_type=multi_gaussian",
        f"trainer.params.precision={args.precision}",
        f"trainer.params.strategy={args.strategy}",
        f"+trainer.params.devices={args.devices}",
        f"trainer.params.num_nodes={args.num_nodes}",
        f"output_dir={_escape_hydra_value(str(eval_dir))}",
        f"cache_path={args.navsim_cache_root / args.cache_name}",
        f"metric_cache_path={args.navsim_cache_root / f'{args.split}_v1_metric_cache'}",
        f"train_test_split={args.split}",
        f"worker={args.score_worker}",
        f"worker.max_workers={score_max_workers}",
        f"worker.use_process_pool={use_process_pool}",
    ]
    command.extend(extra_overrides)
    return command


def _start_process(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str],
    log_file: Path,
    kind: str,
    job: JobSpec,
) -> ProcState:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc._meanfuser_log_handle = log_handle  # type: ignore[attr-defined]
    return ProcState(kind=kind, job=job, proc=proc, log_file=log_file, start_time=dt.datetime.now())


def _finish_process(state: ProcState) -> tuple[int, float]:
    rc = state.proc.wait()
    log_handle = getattr(state.proc, "_meanfuser_log_handle", None)
    if log_handle is not None:
        log_handle.close()
    elapsed = (dt.datetime.now() - state.start_time).total_seconds()
    return rc, elapsed


def _write_summary_csv(path: Path, results: List[ScoreResult]) -> None:
    fieldnames = [
        "exp_name",
        "ckpt_name",
        "ckpt_val_loss",
        "predict_seconds",
        "score_seconds",
        "average_score",
        "average_valid",
        "successful_scenarios",
        "failed_scenarios",
        "status",
        "error_message",
        "prediction_pkl",
        "result_csv",
        "eval_dir",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "exp_name": result.exp_name,
                    "ckpt_name": result.ckpt_name,
                    "ckpt_val_loss": f"{result.ckpt_val_loss:.6f}",
                    "predict_seconds": "" if result.predict_seconds is None else f"{result.predict_seconds:.3f}",
                    "score_seconds": "" if result.score_seconds is None else f"{result.score_seconds:.3f}",
                    "average_score": "" if result.average_score is None else f"{result.average_score:.12f}",
                    "average_valid": "" if result.average_valid is None else str(result.average_valid),
                    "successful_scenarios": "" if result.successful_scenarios is None else result.successful_scenarios,
                    "failed_scenarios": "" if result.failed_scenarios is None else result.failed_scenarios,
                    "status": result.status,
                    "error_message": result.error_message,
                    "prediction_pkl": str(result.prediction_pkl),
                    "result_csv": "" if result.result_csv is None else str(result.result_csv),
                    "eval_dir": str(result.eval_dir),
                }
            )


def _write_run_summary(path: Path, config: ConfigSpec, started: dt.datetime, results: List[ScoreResult]) -> None:
    elapsed = (dt.datetime.now() - started).total_seconds()
    ok_results = [r for r in results if r.status == "ok"]
    lines = [
        f"tag={config.tag}",
        f"score_concurrency={config.score_concurrency}",
        f"score_max_workers={config.score_max_workers}",
        f"tokens_per_chunk={config.tokens_per_chunk}",
        f"elapsed_seconds={elapsed:.3f}",
        f"ok_results={len(ok_results)}",
        f"total_results={len(results)}",
    ]
    for result in results:
        lines.append(
            ",".join(
                [
                    result.exp_name,
                    result.ckpt_name,
                    result.status,
                    "" if result.average_score is None else f"{result.average_score:.12f}",
                    "" if result.average_valid is None else str(result.average_valid),
                    "" if result.successful_scenarios is None else str(result.successful_scenarios),
                    "" if result.failed_scenarios is None else str(result.failed_scenarios),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_one_config(args: argparse.Namespace, config: ConfigSpec, experiments: List[ExperimentSpec]) -> int:
    workspace = args.workspace.resolve()
    repo_root = workspace / "MeanFuser"
    run_pdm_script = repo_root / "navsim" / "planning" / "script" / "run_pdm_score_gpu_v1.py"
    output_root = args.output_root / config.tag
    logs_root = args.log_root / config.tag
    output_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    summary_csv = output_root / "pipeline_summary.csv"
    run_summary = output_root / "pipeline_run_summary.txt"
    started = dt.datetime.now()

    env_base = _prepare_env(workspace)
    env_base["PDM_SCORE_TOKENS_PER_CHUNK"] = str(config.tokens_per_chunk)

    lanes: Dict[str, List[JobSpec]] = {}
    for exp in experiments:
        ckpts = _list_ckpts(exp.train_dir, args.max_ckpts)
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {exp.train_dir}")
        jobs: List[JobSpec] = []
        for ckpt_idx, ckpt in enumerate(ckpts, start=1):
            ckpt_dir = output_root / f"{exp.name}_all_ckpt_pdms" / ckpt.stem
            jobs.append(
                JobSpec(
                    exp=exp,
                    ckpt=ckpt,
                    ckpt_idx=ckpt_idx,
                    eval_dir=ckpt_dir,
                    prediction_pkl=ckpt_dir.parent / f"{ckpt.stem}.pkl",
                )
            )
        lanes[exp.name] = jobs

    lane_active: Dict[str, Optional[ProcState]] = {exp.name: None for exp in experiments}
    lane_next_idx: Dict[str, int] = {exp.name: 0 for exp in experiments}
    score_queue: List[tuple[JobSpec, float]] = []
    active_scores: List[ProcState] = []
    predict_seconds: Dict[tuple[str, str], float] = {}
    results: List[ScoreResult] = []

    def start_next_prediction(exp: ExperimentSpec) -> None:
        next_idx = lane_next_idx[exp.name]
        if next_idx >= len(lanes[exp.name]):
            return
        job = lanes[exp.name][next_idx]
        lane_next_idx[exp.name] += 1
        job.eval_dir.mkdir(parents=True, exist_ok=True)
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = exp.cuda_devices
        cmd = _build_common_overrides(
            args=args,
            run_pdm_script=run_pdm_script,
            ckpt=job.ckpt,
            eval_dir=job.eval_dir,
            prediction_pkl=job.prediction_pkl,
            mode="predict_only",
            score_max_workers=config.score_max_workers,
            use_process_pool=True,
            extra_overrides=exp.overrides,
        )
        log_file = logs_root / exp.name / f"{job.ckpt.stem}.predict.log"
        lane_active[exp.name] = _start_process(cmd, repo_root, env, log_file, "predict", job)
        print(f"[{config.tag}] PREDICT start {exp.name} {job.ckpt.name}", flush=True)

    def start_score(job: JobSpec) -> None:
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = _build_common_overrides(
            args=args,
            run_pdm_script=run_pdm_script,
            ckpt=job.ckpt,
            eval_dir=job.eval_dir,
            prediction_pkl=job.prediction_pkl,
            mode="score_only",
            score_max_workers=config.score_max_workers,
            use_process_pool=True,
            extra_overrides=job.exp.overrides,
        )
        log_file = logs_root / job.exp.name / f"{job.ckpt.stem}.score.log"
        active_scores.append(_start_process(cmd, repo_root, env, log_file, "score", job))
        print(f"[{config.tag}] SCORE start {job.exp.name} {job.ckpt.name}", flush=True)

    for exp in experiments:
        start_next_prediction(exp)

    _write_summary_csv(summary_csv, results)
    _write_run_summary(run_summary, config, started, results)

    while True:
        progressed = False
        for exp in experiments:
            state = lane_active[exp.name]
            if state is None or state.proc.poll() is None:
                continue
            rc, elapsed = _finish_process(state)
            progressed = True
            key = (state.job.exp.name, state.job.ckpt.name)
            predict_seconds[key] = elapsed
            if rc != 0 or not state.job.prediction_pkl.is_file():
                results.append(
                    ScoreResult(
                        exp_name=state.job.exp.name,
                        ckpt_name=state.job.ckpt.name,
                        ckpt_val_loss=_extract_val_loss_from_name(state.job.ckpt),
                        predict_seconds=elapsed,
                        score_seconds=None,
                        average_score=None,
                        average_valid=None,
                        successful_scenarios=None,
                        failed_scenarios=None,
                        prediction_pkl=state.job.prediction_pkl,
                        result_csv=None,
                        eval_dir=state.job.eval_dir,
                        status="predict_failed",
                        error_message=f"return_code={rc}, log={state.log_file}",
                    )
                )
                print(f"[{config.tag}] PREDICT failed {state.job.exp.name} {state.job.ckpt.name}", flush=True)
            else:
                score_queue.append((state.job, elapsed))
                print(
                    f"[{config.tag}] PREDICT done {state.job.exp.name} {state.job.ckpt.name} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
            lane_active[exp.name] = None
            start_next_prediction(exp)

        while score_queue and len(active_scores) < config.score_concurrency:
            job, _ = score_queue.pop(0)
            start_score(job)
            progressed = True

        for state in list(active_scores):
            if state.proc.poll() is None:
                continue
            rc, elapsed = _finish_process(state)
            active_scores.remove(state)
            progressed = True
            csv_path = _find_latest_csv(state.job.eval_dir)
            key = (state.job.exp.name, state.job.ckpt.name)
            pred_elapsed = predict_seconds.get(key)
            if rc != 0 or csv_path is None:
                results.append(
                    ScoreResult(
                        exp_name=state.job.exp.name,
                        ckpt_name=state.job.ckpt.name,
                        ckpt_val_loss=_extract_val_loss_from_name(state.job.ckpt),
                        predict_seconds=pred_elapsed,
                        score_seconds=elapsed,
                        average_score=None,
                        average_valid=None,
                        successful_scenarios=None,
                        failed_scenarios=None,
                        prediction_pkl=state.job.prediction_pkl,
                        result_csv=csv_path,
                        eval_dir=state.job.eval_dir,
                        status="score_failed",
                        error_message=f"return_code={rc}, log={state.log_file}",
                    )
                )
                print(f"[{config.tag}] SCORE failed {state.job.exp.name} {state.job.ckpt.name}", flush=True)
            else:
                try:
                    avg_valid, avg_score, succ, fail = _read_average_row(csv_path)
                    results.append(
                        ScoreResult(
                            exp_name=state.job.exp.name,
                            ckpt_name=state.job.ckpt.name,
                            ckpt_val_loss=_extract_val_loss_from_name(state.job.ckpt),
                            predict_seconds=pred_elapsed,
                            score_seconds=elapsed,
                            average_score=avg_score,
                            average_valid=avg_valid,
                            successful_scenarios=succ,
                            failed_scenarios=fail,
                            prediction_pkl=state.job.prediction_pkl,
                            result_csv=csv_path,
                            eval_dir=state.job.eval_dir,
                            status="ok",
                            error_message="",
                        )
                    )
                    print(
                        f"[{config.tag}] SCORE done {state.job.exp.name} {state.job.ckpt.name} "
                        f"score={avg_score:.6f} valid={avg_valid} success={succ} failed={fail} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    results.append(
                        ScoreResult(
                            exp_name=state.job.exp.name,
                            ckpt_name=state.job.ckpt.name,
                            ckpt_val_loss=_extract_val_loss_from_name(state.job.ckpt),
                            predict_seconds=pred_elapsed,
                            score_seconds=elapsed,
                            average_score=None,
                            average_valid=None,
                            successful_scenarios=None,
                            failed_scenarios=None,
                            prediction_pkl=state.job.prediction_pkl,
                            result_csv=csv_path,
                            eval_dir=state.job.eval_dir,
                            status="parse_failed",
                            error_message=str(exc),
                        )
                    )

        if progressed:
            _write_summary_csv(summary_csv, results)
            _write_run_summary(run_summary, config, started, results)

        all_predict_done = all(
            lane_active[exp.name] is None and lane_next_idx[exp.name] >= len(lanes[exp.name]) for exp in experiments
        )
        if all_predict_done and not score_queue and not active_scores:
            break

        time.sleep(args.poll_interval)

    _write_summary_csv(summary_csv, results)
    _write_run_summary(run_summary, config, started, results)
    failed = [r for r in results if r.status != "ok"]
    return 1 if failed else 0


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
        configs.append(
            ConfigSpec(
                tag=tag,
                score_concurrency=score_concurrency,
                score_max_workers=score_max_workers,
                tokens_per_chunk=tokens_per_chunk,
            )
        )
    return configs


def _parse_args() -> argparse.Namespace:
    workspace = _default_workspace()
    repo_root = workspace / "MeanFuser"
    parser = argparse.ArgumentParser(description="Benchmark pipelined no-arm PDMS evaluation.")
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--python-exe", type=Path, default=_default_python_exe())
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "exp" / "meanfuser_pdms_pipeline_benchmark" / "no_arm_dual_eval",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=repo_root / "exp" / "train_logs" / "no_arm_pdms_pipeline_benchmark",
    )
    parser.add_argument("--max-ckpts", type=int, default=2)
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
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        help="Benchmark config as tag=name,score_concurrency=N,workers=N,chunk=N. Can be repeated.",
    )
    args = parser.parse_args()
    args.navsim_cache_root = args.workspace / "cache"
    if args.config is None:
        args.config = [
            "tag=sc4_w64_chunk32,score_concurrency=4,workers=64,chunk=32",
        ]
    return args


def main() -> int:
    args = _parse_args()
    repo_root = args.workspace / "MeanFuser"
    experiments = [
        ExperimentSpec(
            name="no_arm_no_rowcol_baseline",
            cuda_devices="0,1,2,3",
            train_dir=repo_root / "exp" / "meanfuser_training" / "no_arm_no_rowcol_baseline",
            overrides=[
                "+agent.config.score_loss_weight=2.0",
                "+agent.config.use_row_wise_interaction=False",
                "+agent.config.use_col_wise_interaction=False",
                "+agent.config.row_col_interaction_layers=1",
                "+agent.config.agent_trajectory_weight=0.2",
                "+agent.config.use_independent_agent_branch=True",
                "+agent.config.agent_aux_layers=3",
                "+agent.config.agent_detach_memory=True",
                "+agent.config.use_m2a=False",
            ],
        ),
        ExperimentSpec(
            name="no_arm_row_only",
            cuda_devices="4,5,6,7",
            train_dir=repo_root / "exp" / "meanfuser_training" / "no_arm_row_only",
            overrides=[
                "+agent.config.score_loss_weight=2.0",
                "+agent.config.use_row_wise_interaction=True",
                "+agent.config.use_col_wise_interaction=False",
                "+agent.config.row_col_interaction_layers=1",
                "+agent.config.agent_trajectory_weight=0.2",
                "+agent.config.use_independent_agent_branch=True",
                "+agent.config.agent_aux_layers=3",
                "+agent.config.agent_detach_memory=True",
                "+agent.config.use_m2a=False",
            ],
        ),
    ]

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.log_root.mkdir(parents=True, exist_ok=True)
    configs = _parse_config_specs(args.config)
    overall_rc = 0
    for config in configs:
        print("=" * 100, flush=True)
        print(
            f"Running {config.tag}: score_concurrency={config.score_concurrency}, "
            f"workers={config.score_max_workers}, chunk={config.tokens_per_chunk}",
            flush=True,
        )
        rc = _run_one_config(args, config, experiments)
        overall_rc = max(overall_rc, rc)
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())