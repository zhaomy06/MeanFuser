#!/usr/bin/env python3
"""Accelerated all-checkpoint PDMS evaluation for one training directory.

This is the accelerated replacement for ``run_all_train_ckpt_pdms.py``. It keeps
PDMS results stable by preserving ``batch_size=32`` and splitting each checkpoint
into two stages:

1. ``pipeline_mode=predict_only``: run GPU inference once and save predictions to
   a fixed pickle.
2. ``pipeline_mode=score_only``: run CPU PDMS scoring from that pickle.

The default mode runs all missing checkpoint predictions in one resident DDP
process, reusing the same dataloader and trainer while only swapping checkpoint
weights. As each prediction pickle is written, CPU scoring starts in parallel.
``--no-resident-predict`` restores the older mode that launches one predict
subprocess per checkpoint. By default it writes the same summary files as
``run_all_train_ckpt_pdms.py`` under
``exp/meanfuser_pdms_my_train`` and uses the validated fastest scoring
configuration:
``score_concurrency=16, score_max_workers=64, tokens_per_chunk=32``.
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


def _default_output_root(workspace: Path) -> Path:
    return workspace / "MeanFuser" / "exp" / "meanfuser_pdms_my_train"


def _default_log_root(workspace: Path) -> Path:
    return workspace / "MeanFuser" / "exp" / "train_logs" / "all_ckpt_pdms_acceleration"


def _default_python_exe() -> Path:
    meanfuser_python = Path("/data/zhaomy/conda_env/meanfuser/bin/python")
    if meanfuser_python.exists():
        return meanfuser_python
    return Path(sys.executable)


DEFAULT_CUDA_DEVICES = "0,1,2,3"
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 8
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_DEVICES = 4
DEFAULT_SCORE_CONCURRENCY = 16
DEFAULT_SCORE_MAX_WORKERS = 64
DEFAULT_TOKENS_PER_CHUNK = 32
DEFAULT_RESIDENT_PREDICT = True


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


def _find_latest_csv(path: Path) -> Optional[Path]:
    csvs = list(path.glob("*.csv"))
    if not csvs:
        return None
    csvs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return csvs[0]


def _read_average_row(csv_path: Path) -> tuple[bool, float, Optional[float], int, int]:
    average_valid: Optional[bool] = None
    average_score: Optional[float] = None
    average_diversity: Optional[float] = None
    successful = 0
    failed = 0

    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        if row.get("token", "") == "average":
            average_valid = row.get("valid", "").strip().lower() == "true"
            average_score = float(row.get("score", "nan"))
            if row.get("D", "") != "":
                average_diversity = float(row["D"])
        elif row.get("valid", "").strip().lower() == "true":
            successful += 1
        else:
            failed += 1

    if average_valid is None or average_score is None:
        raise ValueError(f"Could not find average row in CSV: {csv_path}")
    return average_valid, average_score, average_diversity, successful, failed


def _compute_diversity_for_csv(
    python_exe: Path,
    diversity_script: Path,
    prediction_pkl: Path,
    pdms_csv: Path,
) -> float:
    subprocess.run(
        [
            str(python_exe),
            str(diversity_script),
            "--prediction-pkl",
            str(prediction_pkl),
            "--pdms-csv",
            str(pdms_csv),
        ],
        check=True,
    )
    _, _, average_diversity, _, _ = _read_average_row(pdms_csv)
    if average_diversity is None:
        raise ValueError(f"D column was not written to CSV: {pdms_csv}")
    return average_diversity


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


@dataclass(frozen=True)
class ConfigSpec:
    tag: str
    score_concurrency: int
    score_max_workers: int
    tokens_per_chunk: int


@dataclass(frozen=True)
class JobSpec:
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
class EvalResult:
    ckpt_path: Path
    ckpt_name: str
    ckpt_val_loss: float
    predict_seconds: Optional[float]
    score_seconds: Optional[float]
    average_diversity: Optional[float]
    prediction_pkl: Path
    eval_output_dir: Path
    result_csv: Optional[Path]
    average_valid: Optional[bool]
    average_score: Optional[float]
    successful_scenarios: Optional[int]
    failed_scenarios: Optional[int]
    status: str
    error_message: str


@dataclass
class OracleSummary:
    ckpt_name: str
    ckpt_path: Path
    ckpt_val_loss: float
    result_csv: Path
    oracle_pdms: float
    scorer_selected_pdms: float
    average_gap: float
    scorer_best_count: int
    valid_scenarios: int
    failed_scenarios: int
    scorer_best_ratio: float
    average_scorer_pdms_rank: float
    oracle_index_counts: Dict[int, int]
    score_argmax_counts: Dict[int, int]
    score_argmax_rank_counts: Dict[int, int]
    proposal_average_scores: Dict[int, float]


def _build_eval_command(
    args: argparse.Namespace,
    run_pdm_script: Path,
    ckpt: Path,
    eval_dir: Path,
    prediction_pkl: Path,
    mode: str,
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
        f"worker.max_workers={args.score_max_workers}",
        f"worker.use_process_pool={not args.score_thread_pool}",
    ]
    if mode == "predict_only" and args.predict_seed is not None:
        command.append(f"+predict_seed={args.predict_seed}")
    if mode != "predict_only":
        command.append(f"+pdm_score_mode={args.pdm_score_mode}")
    command.extend(args.agent_config_override)
    return command


def _build_resident_predict_command(
    args: argparse.Namespace,
    run_multi_ckpt_script: Path,
    jobs: List[JobSpec],
    output_dir: Path,
) -> List[str]:
    ckpt_list = ",".join(_escape_hydra_value(str(job.ckpt)) for job in jobs)
    prediction_list = ",".join(_escape_hydra_value(str(job.prediction_pkl)) for job in jobs)
    command = [
        str(args.python_exe),
        str(run_multi_ckpt_script),
        "agent=meanfuser_agent",
        f"+multi_ckpt_paths=[{ckpt_list}]",
        f"+multi_prediction_pkl_paths=[{prediction_list}]",
        f"dataloader.params.batch_size={args.batch_size}",
        f"dataloader.params.num_workers={args.num_workers}",
        f"dataloader.params.prefetch_factor={args.prefetch_factor}",
        "agent.config.num_proposals=8",
        "agent.config.noise_type=multi_gaussian",
        f"trainer.params.precision={args.precision}",
        f"trainer.params.strategy={args.strategy}",
        f"+trainer.params.devices={args.devices}",
        f"trainer.params.num_nodes={args.num_nodes}",
        f"output_dir={_escape_hydra_value(str(output_dir))}",
        f"cache_path={args.navsim_cache_root / args.cache_name}",
        f"metric_cache_path={args.navsim_cache_root / f'{args.split}_v1_metric_cache'}",
        f"train_test_split={args.split}",
        f"worker={args.score_worker}",
        f"worker.max_workers={args.score_max_workers}",
        f"worker.use_process_pool={not args.score_thread_pool}",
    ]
    if args.predict_seed is not None:
        command.append(f"+predict_seed={args.predict_seed}")
    command.extend(args.agent_config_override)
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


def _write_legacy_summary_csv(path: Path, results: Iterable[EvalResult]) -> None:
    fieldnames = [
        "ckpt_name",
        "ckpt_path",
        "ckpt_val_loss",
        "average_score",
        "average_diversity",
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
        for result in results:
            writer.writerow(
                {
                    "ckpt_name": result.ckpt_name,
                    "ckpt_path": str(result.ckpt_path),
                    "ckpt_val_loss": "" if result.ckpt_val_loss == float("inf") else f"{result.ckpt_val_loss:.6f}",
                    "average_score": "" if result.average_score is None else f"{result.average_score:.12f}",
                    "average_diversity": "" if result.average_diversity is None else f"{result.average_diversity:.12f}",
                    "average_valid": "" if result.average_valid is None else str(result.average_valid),
                    "successful_scenarios": "" if result.successful_scenarios is None else result.successful_scenarios,
                    "failed_scenarios": "" if result.failed_scenarios is None else result.failed_scenarios,
                    "status": result.status,
                    "error_message": result.error_message,
                    "eval_output_dir": str(result.eval_output_dir),
                    "result_csv": "" if result.result_csv is None else str(result.result_csv),
                }
            )


def _write_legacy_summary_md(path: Path, results: List[EvalResult]) -> None:
    lines = [
        "# All CKPT PDMS Summary",
        "",
        "| Rank | CKPT | val_loss | PDMS score | D | avg_valid | success | failed | status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    sortable = []
    for result in results:
        score = -1.0 if result.average_score is None else result.average_score
        sortable.append((score, result))
    sortable.sort(key=lambda item: item[0], reverse=True)

    for rank, (_, result) in enumerate(sortable, start=1):
        val_loss = "NA" if result.ckpt_val_loss == float("inf") else f"{result.ckpt_val_loss:.4f}"
        pdms = "NA" if result.average_score is None else f"{result.average_score:.6f}"
        diversity = "NA" if result.average_diversity is None else f"{result.average_diversity:.6f}"
        avg_valid = "NA" if result.average_valid is None else str(result.average_valid)
        succ = "NA" if result.successful_scenarios is None else str(result.successful_scenarios)
        fail = "NA" if result.failed_scenarios is None else str(result.failed_scenarios)
        lines.append(
            f"| {rank} | {result.ckpt_name} | {val_loss} | {pdms} | {diversity} | {avg_valid} | {succ} | {fail} | {result.status} |"
        )

    lines.extend(["", "## Files", ""])
    for result in results:
        lines.append(f"- {result.ckpt_name}: {result.eval_output_dir}")
        if result.result_csv is not None:
            lines.append(f"  - csv: {result.result_csv}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _int_from_float_string(value: str) -> int:
    return int(float(value))


def _read_oracle_summary(result: EvalResult) -> Optional[OracleSummary]:
    if result.result_csv is None or not result.result_csv.is_file():
        return None

    with result.result_csv.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows or "pdms_oracle_index" not in rows[0]:
        return None

    scene_rows = [row for row in rows if row.get("token", "") != "average"]
    average_rows = [row for row in rows if row.get("token", "") == "average"]
    if not average_rows:
        raise ValueError(f"Could not find average row in oracle CSV: {result.result_csv}")
    average_row = average_rows[-1]

    oracle_index_counts: Dict[int, int] = {}
    score_argmax_counts: Dict[int, int] = {}
    score_argmax_rank_counts: Dict[int, int] = {}
    scorer_best_count = 0
    valid_scenarios = 0
    failed_scenarios = 0

    for row in scene_rows:
        if row.get("valid", "").strip().lower() == "true":
            valid_scenarios += 1
        else:
            failed_scenarios += 1
            continue
        oracle_index = _int_from_float_string(row["pdms_oracle_index"])
        score_argmax_index = _int_from_float_string(row["score_argmax_index"])
        score_argmax_rank = _int_from_float_string(row["score_argmax_pdms_rank"])
        oracle_index_counts[oracle_index] = oracle_index_counts.get(oracle_index, 0) + 1
        score_argmax_counts[score_argmax_index] = score_argmax_counts.get(score_argmax_index, 0) + 1
        score_argmax_rank_counts[score_argmax_rank] = score_argmax_rank_counts.get(score_argmax_rank, 0) + 1
        if score_argmax_rank == 1:
            scorer_best_count += 1

    proposal_average_scores = {}
    for proposal_idx in range(8):
        key = f"pdms_proposal_score_{proposal_idx}"
        if key in average_row and average_row[key] != "":
            proposal_average_scores[proposal_idx] = float(average_row[key])

    scorer_best_ratio = scorer_best_count / valid_scenarios if valid_scenarios > 0 else float("nan")
    return OracleSummary(
        ckpt_name=result.ckpt_name,
        ckpt_path=result.ckpt_path,
        ckpt_val_loss=result.ckpt_val_loss,
        result_csv=result.result_csv,
        oracle_pdms=float(average_row["score"]),
        scorer_selected_pdms=float(average_row["pdms_score_argmax"]),
        average_gap=float(average_row["pdms_oracle_gap"]),
        scorer_best_count=scorer_best_count,
        valid_scenarios=valid_scenarios,
        failed_scenarios=failed_scenarios,
        scorer_best_ratio=scorer_best_ratio,
        average_scorer_pdms_rank=float(average_row["score_argmax_pdms_rank"]),
        oracle_index_counts=dict(sorted(oracle_index_counts.items())),
        score_argmax_counts=dict(sorted(score_argmax_counts.items())),
        score_argmax_rank_counts=dict(sorted(score_argmax_rank_counts.items())),
        proposal_average_scores=proposal_average_scores,
    )


def _collect_oracle_summaries(results: List[EvalResult]) -> List[OracleSummary]:
    summaries = []
    for result in results:
        if result.status not in {"ok", "skipped_existing"}:
            continue
        summary = _read_oracle_summary(result)
        if summary is not None:
            summaries.append(summary)
    summaries.sort(key=lambda item: item.oracle_pdms, reverse=True)
    return summaries


def _write_oracle_summary_csv(path: Path, summaries: List[OracleSummary]) -> None:
    fieldnames = [
        "rank",
        "ckpt_name",
        "ckpt_path",
        "ckpt_val_loss",
        "oracle_pdms",
        "scorer_selected_pdms",
        "average_gap",
        "scorer_best_ratio",
        "scorer_best_count",
        "valid_scenarios",
        "failed_scenarios",
        "average_scorer_pdms_rank",
        "oracle_index_counts",
        "score_argmax_counts",
        "score_argmax_rank_counts",
        "proposal_average_scores",
        "result_csv",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, summary in enumerate(summaries, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "ckpt_name": summary.ckpt_name,
                    "ckpt_path": str(summary.ckpt_path),
                    "ckpt_val_loss": "" if summary.ckpt_val_loss == float("inf") else f"{summary.ckpt_val_loss:.6f}",
                    "oracle_pdms": f"{summary.oracle_pdms:.12f}",
                    "scorer_selected_pdms": f"{summary.scorer_selected_pdms:.12f}",
                    "average_gap": f"{summary.average_gap:.12f}",
                    "scorer_best_ratio": f"{summary.scorer_best_ratio:.12f}",
                    "scorer_best_count": summary.scorer_best_count,
                    "valid_scenarios": summary.valid_scenarios,
                    "failed_scenarios": summary.failed_scenarios,
                    "average_scorer_pdms_rank": f"{summary.average_scorer_pdms_rank:.12f}",
                    "oracle_index_counts": summary.oracle_index_counts,
                    "score_argmax_counts": summary.score_argmax_counts,
                    "score_argmax_rank_counts": summary.score_argmax_rank_counts,
                    "proposal_average_scores": summary.proposal_average_scores,
                    "result_csv": str(summary.result_csv),
                }
            )


def _format_count_dict(values: Dict[int, int]) -> str:
    if not values:
        return "NA"
    return ", ".join(f"{key}:{value}" for key, value in sorted(values.items()))


def _format_score_dict(values: Dict[int, float]) -> str:
    if not values:
        return "NA"
    return ", ".join(f"{key}:{value:.6f}" for key, value in sorted(values.items()))


def _write_oracle_summary_md(path: Path, summaries: List[OracleSummary]) -> None:
    lines = [
        "# All CKPT PDMS Oracle Summary",
        "",
        "This summary is generated when PDMS oracle columns are present in the result CSV.",
        "`Oracle PDMS` is the average score if every scenario selects its best-PDMS proposal.",
        "`Scorer PDMS` is the average PDMS of the proposal selected by the model score head.",
        "",
        "| Rank | CKPT | val_loss | Oracle PDMS | Scorer PDMS | Avg gap | Best pick % | Best picks | Avg rank | success | failed |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, summary in enumerate(summaries, start=1):
        val_loss = "NA" if summary.ckpt_val_loss == float("inf") else f"{summary.ckpt_val_loss:.4f}"
        best_ratio = summary.scorer_best_ratio * 100.0
        lines.append(
            f"| {rank} | {summary.ckpt_name} | {val_loss} | {summary.oracle_pdms:.6f} | "
            f"{summary.scorer_selected_pdms:.6f} | {summary.average_gap:.6f} | {best_ratio:.2f}% | "
            f"{summary.scorer_best_count}/{summary.valid_scenarios} | {summary.average_scorer_pdms_rank:.4f} | "
            f"{summary.valid_scenarios} | {summary.failed_scenarios} |"
        )

    lines.extend(["", "## Details", ""])
    for summary in summaries:
        lines.extend(
            [
                f"### {summary.ckpt_name}",
                "",
                f"- result_csv: {summary.result_csv}",
                f"- ckpt_path: {summary.ckpt_path}",
                f"- oracle_pdms: {summary.oracle_pdms:.12f}",
                f"- scorer_selected_pdms: {summary.scorer_selected_pdms:.12f}",
                f"- average_gap: {summary.average_gap:.12f}",
                f"- scorer_best_ratio: {summary.scorer_best_ratio:.12f}",
                f"- scorer_best_count: {summary.scorer_best_count}/{summary.valid_scenarios}",
                f"- average_scorer_pdms_rank: {summary.average_scorer_pdms_rank:.12f}",
                f"- oracle_index_counts: {_format_count_dict(summary.oracle_index_counts)}",
                f"- score_argmax_counts: {_format_count_dict(summary.score_argmax_counts)}",
                f"- score_argmax_rank_counts: {_format_count_dict(summary.score_argmax_rank_counts)}",
                f"- proposal_average_scores: {_format_score_dict(summary.proposal_average_scores)}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_all_summaries(
    legacy_summary_csv: Path,
    legacy_summary_md: Path,
    oracle_summary_csv: Path,
    oracle_summary_md: Path,
    results: List[EvalResult],
) -> None:
    _write_legacy_summary_csv(legacy_summary_csv, results)
    _write_legacy_summary_md(legacy_summary_md, results)
    oracle_summaries = _collect_oracle_summaries(results)
    if oracle_summaries:
        _write_oracle_summary_csv(oracle_summary_csv, oracle_summaries)
        _write_oracle_summary_md(oracle_summary_md, oracle_summaries)


def _parse_args() -> argparse.Namespace:
    workspace = _default_workspace()
    parser = argparse.ArgumentParser(description="Accelerated all-checkpoint PDMS evaluation for one training directory.")
    parser.add_argument(
        "train_dir_arg",
        nargs="?",
        type=Path,
        help="Training run directory containing .ckpt files. Can also be passed via --train-dir.",
    )
    parser.add_argument("--train-dir", type=Path, default=None, help="Training run directory containing .ckpt files.")
    parser.add_argument(
        "--batch-name",
        default=None,
        help="Optional output directory name prefix. Defaults to the training directory name.",
    )
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--log-root", type=Path, default=None)
    parser.add_argument("--python-exe", type=Path, default=_default_python_exe())
    parser.add_argument("--cuda-devices", default=DEFAULT_CUDA_DEVICES, help="Four GPUs used by the predict stage, e.g. 4,5,6,7.")
    parser.add_argument("--split", default="navtest", choices=["navtest", "navtrain", "trainval", "test"])
    parser.add_argument("--cache-name", default="traintest_v1_agent_future_cache")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--prefetch-factor", type=int, default=DEFAULT_PREFETCH_FACTOR)
    parser.add_argument("--precision", default="16-mixed")
    parser.add_argument("--strategy", default="ddp")
    parser.add_argument("--devices", type=int, default=DEFAULT_DEVICES)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--score-worker", default="single_machine_thread_pool")
    parser.add_argument("--pdm-score-mode", default="trajectory", choices=["trajectory", "pdms_oracle"])
    parser.add_argument("--score-concurrency", type=int, default=DEFAULT_SCORE_CONCURRENCY)
    parser.add_argument("--score-max-workers", type=int, default=DEFAULT_SCORE_MAX_WORKERS)
    parser.add_argument("--tokens-per-chunk", type=int, default=DEFAULT_TOKENS_PER_CHUNK)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--max-ckpts", type=int, default=0, help="Evaluate at most N checkpoints (0 means all).")
    parser.add_argument(
        "--resident-predict",
        dest="resident_predict",
        action="store_true",
        default=DEFAULT_RESIDENT_PREDICT,
        help="Predict missing checkpoints in one resident DDP process to reuse dataloader and startup cost (default).",
    )
    parser.add_argument(
        "--no-resident-predict",
        dest="resident_predict",
        action="store_false",
        help="Use the older per-checkpoint predict subprocess mode.",
    )
    parser.add_argument(
        "--predict-seed",
        type=int,
        default=None,
        help="Optional seed reset before each checkpoint predict. Only needed for bit-exact comparison/debugging.",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip checkpoints with an existing valid CSV.")
    parser.add_argument(
        "--no-reuse-predictions",
        action="store_true",
        help="Do not reuse existing prediction .pkl files when the score CSV is missing.",
    )
    parser.add_argument(
        "--score-thread-pool",
        action="store_true",
        help="Use ThreadPoolExecutor for scoring instead of the default ProcessPoolExecutor.",
    )
    parser.add_argument(
        "--agent-config-override",
        action="append",
        default=[],
        help="Extra Hydra override passed to each evaluation command. May be specified multiple times.",
    )
    args = parser.parse_args()

    train_dir = args.train_dir if args.train_dir is not None else args.train_dir_arg
    if train_dir is None:
        parser.error("A training checkpoint directory is required, either as a positional argument or --train-dir.")
    args.train_dir = train_dir
    args.navsim_cache_root = args.workspace / "cache"
    return args


def main() -> int:
    args = _parse_args()
    workspace = args.workspace.resolve()
    repo_root = workspace / "MeanFuser"
    run_pdm_script = repo_root / "navsim" / "planning" / "script" / "run_pdm_score_gpu_v1.py"
    run_multi_ckpt_script = repo_root / "navsim" / "planning" / "script" / "run_pdm_predict_multi_ckpt.py"
    diversity_script = repo_root / "scripts" / "evaluation" / "compute_multimodal_diversity.py"
    train_dir = args.train_dir.resolve()
    output_root = _default_output_root(workspace) if args.output_root is None else args.output_root.resolve()
    log_root = _default_log_root(workspace) if args.log_root is None else args.log_root.resolve()

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not run_pdm_script.is_file():
        raise FileNotFoundError(f"Evaluation script not found: {run_pdm_script}")
    if not diversity_script.is_file():
        raise FileNotFoundError(f"Diversity script not found: {diversity_script}")
    if args.resident_predict and not run_multi_ckpt_script.is_file():
        raise FileNotFoundError(f"Resident predict script not found: {run_multi_ckpt_script}")

    ckpts = _list_ckpts(train_dir, args.max_ckpts)
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found in: {train_dir}")

    config = ConfigSpec(
        tag=f"sc{args.score_concurrency}_w{args.score_max_workers}_chunk{args.tokens_per_chunk}",
        score_concurrency=args.score_concurrency,
        score_max_workers=args.score_max_workers,
        tokens_per_chunk=args.tokens_per_chunk,
    )
    batch_name = args.batch_name if args.batch_name is not None else train_dir.name
    base_batch_name = f"{batch_name}_all_ckpt_pdms"
    if args.pdm_score_mode == "pdms_oracle":
        batch_output_root = output_root / base_batch_name / "pdms_oracle"
        batch_log_root = log_root / base_batch_name / "pdms_oracle"
    else:
        batch_output_root = output_root / base_batch_name
        batch_log_root = log_root / base_batch_name
    batch_output_root.mkdir(parents=True, exist_ok=True)
    batch_log_root.mkdir(parents=True, exist_ok=True)

    legacy_summary_csv = batch_output_root / "all_ckpt_pdms_summary.csv"
    legacy_summary_md = batch_output_root / "all_ckpt_pdms_summary.md"
    oracle_summary_csv = batch_output_root / "all_ckpt_pdms_oracle_summary.csv"
    oracle_summary_md = batch_output_root / "all_ckpt_pdms_oracle_summary.md"
    started = dt.datetime.now()

    env_base = _prepare_env(workspace)
    env_base["PDM_SCORE_TOKENS_PER_CHUNK"] = str(config.tokens_per_chunk)

    jobs = [
        JobSpec(
            ckpt=ckpt,
            ckpt_idx=idx,
            eval_dir=batch_output_root / ckpt.stem,
            prediction_pkl=batch_output_root / f"{ckpt.stem}.pkl",
        )
        for idx, ckpt in enumerate(ckpts, start=1)
    ]

    print("=" * 100, flush=True)
    print(f"Train dir:   {train_dir}", flush=True)
    print(f"CKPT count:  {len(jobs)}", flush=True)
    print(f"Output root: {batch_output_root}", flush=True)
    print(f"Log root:    {batch_log_root}", flush=True)
    print(f"CUDA GPUs:   {args.cuda_devices}", flush=True)
    print(f"Predict:     {'resident multi-ckpt' if args.resident_predict else 'per-ckpt subprocess'}", flush=True)
    if args.predict_seed is not None:
        print(f"Predict seed:{args.predict_seed:>5}", flush=True)
    print(
        f"Config:      score_concurrency={config.score_concurrency}, "
        f"workers={config.score_max_workers}, chunk={config.tokens_per_chunk}, batch_size={args.batch_size}, "
        f"pdm_score_mode={args.pdm_score_mode}",
        flush=True,
    )
    print("=" * 100, flush=True)

    pending_predictions: List[JobSpec] = []
    score_queue: List[tuple[JobSpec, Optional[float]]] = []
    active_predict: Optional[ProcState] = None
    active_scores: List[ProcState] = []
    predict_seconds: Dict[str, float] = {}
    results: List[EvalResult] = []

    def make_status_result(
        job: JobSpec,
        status: str,
        error_message: str = "",
        predict_seconds: Optional[float] = None,
        score_seconds: Optional[float] = None,
        result_csv: Optional[Path] = None,
    ) -> EvalResult:
        return EvalResult(
            ckpt_path=job.ckpt,
            ckpt_name=job.ckpt.name,
            ckpt_val_loss=_extract_val_loss_from_name(job.ckpt),
            predict_seconds=predict_seconds,
            score_seconds=score_seconds,
            average_diversity=None,
            prediction_pkl=job.prediction_pkl,
            eval_output_dir=job.eval_dir,
            result_csv=result_csv,
            average_valid=None,
            average_score=None,
            successful_scenarios=None,
            failed_scenarios=None,
            status=status,
            error_message=error_message,
        )

    def upsert_result(result: EvalResult) -> None:
        for idx, existing in enumerate(results):
            if existing.ckpt_name == result.ckpt_name:
                results[idx] = result
                return
        results.append(result)

    for job in jobs:
        job.eval_dir.mkdir(parents=True, exist_ok=True)
        existing_csv = _find_latest_csv(job.eval_dir)
        if args.skip_existing and existing_csv is not None:
            try:
                avg_valid, avg_score, avg_diversity, succ, fail = _read_average_row(existing_csv)
                upsert_result(
                    EvalResult(
                        ckpt_path=job.ckpt,
                        ckpt_name=job.ckpt.name,
                        ckpt_val_loss=_extract_val_loss_from_name(job.ckpt),
                        predict_seconds=None,
                        score_seconds=None,
                        average_diversity=avg_diversity,
                        prediction_pkl=job.prediction_pkl,
                        eval_output_dir=job.eval_dir,
                        result_csv=existing_csv,
                        average_valid=avg_valid,
                        average_score=avg_score,
                        successful_scenarios=succ,
                        failed_scenarios=fail,
                        status="skipped_existing",
                        error_message="",
                    )
                )
                diversity_msg = "NA" if avg_diversity is None else f"{avg_diversity:.6f}"
                print(f"[{job.ckpt_idx}/{len(jobs)}] SKIP existing {job.ckpt.name} score={avg_score:.6f} D={diversity_msg}", flush=True)
                continue
            except Exception as exc:
                print(f"[{job.ckpt_idx}/{len(jobs)}] Existing CSV parse failed for {job.ckpt.name}: {exc}", flush=True)
        if job.prediction_pkl.is_file() and not args.no_reuse_predictions:
            score_queue.append((job, None))
            upsert_result(make_status_result(job, "queued_score"))
            print(f"[{job.ckpt_idx}/{len(jobs)}] REUSE prediction {job.prediction_pkl.name}", flush=True)
        else:
            pending_predictions.append(job)
            upsert_result(make_status_result(job, "pending_predict"))

    _write_all_summaries(
        legacy_summary_csv,
        legacy_summary_md,
        oracle_summary_csv,
        oracle_summary_md,
        results,
    )

    def start_prediction(job: JobSpec) -> ProcState:
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_devices
        cmd = _build_eval_command(args, run_pdm_script, job.ckpt, job.eval_dir, job.prediction_pkl, "predict_only")
        log_file = batch_log_root / f"{job.ckpt.stem}.predict.log"
        print(f"[{job.ckpt_idx}/{len(jobs)}] PREDICT start {job.ckpt.name}", flush=True)
        return _start_process(cmd, repo_root, env, log_file, "predict", job)

    def start_resident_predictions(missing_jobs: List[JobSpec]) -> Optional[ProcState]:
        if not missing_jobs:
            return None
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_devices
        cmd = _build_resident_predict_command(args, run_multi_ckpt_script, missing_jobs, batch_output_root)
        log_file = batch_log_root / "resident_multi_predict.log"
        first_idx = missing_jobs[0].ckpt_idx
        last_idx = missing_jobs[-1].ckpt_idx
        print(
            f"[{first_idx}-{last_idx}/{len(jobs)}] RESIDENT PREDICT start {len(missing_jobs)} checkpoints",
            flush=True,
        )
        return _start_process(cmd, repo_root, env, log_file, "resident_predict", missing_jobs[0])

    def start_score(job: JobSpec) -> None:
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = _build_eval_command(args, run_pdm_script, job.ckpt, job.eval_dir, job.prediction_pkl, "score_only")
        log_file = batch_log_root / f"{job.ckpt.stem}.score.log"
        upsert_result(make_status_result(job, "score_running"))
        active_scores.append(_start_process(cmd, repo_root, env, log_file, "score", job))
        print(f"[{job.ckpt_idx}/{len(jobs)}] SCORE start {job.ckpt.name}", flush=True)

    resident_pending: List[JobSpec] = []
    if args.resident_predict:
        resident_pending = list(pending_predictions)
        if args.no_reuse_predictions:
            for job in resident_pending:
                if job.prediction_pkl.is_file():
                    job.prediction_pkl.unlink()
        active_predict = start_resident_predictions(resident_pending)
        pending_predictions = []
    elif pending_predictions:
        active_predict = start_prediction(pending_predictions.pop(0))

    while True:
        progressed = False

        if active_predict is not None and active_predict.kind == "resident_predict":
            for job in list(resident_pending):
                if not job.prediction_pkl.is_file():
                    continue
                elapsed = (dt.datetime.now() - active_predict.start_time).total_seconds()
                predict_seconds[job.ckpt.name] = elapsed
                score_queue.append((job, elapsed))
                resident_pending.remove(job)
                progressed = True
                print(f"[{job.ckpt_idx}/{len(jobs)}] RESIDENT PREDICT pkl ready {job.ckpt.name} elapsed={elapsed:.1f}s", flush=True)

            if active_predict.proc.poll() is not None:
                state = active_predict
                rc, elapsed = _finish_process(state)
                active_predict = None
                progressed = True
                for job in list(resident_pending):
                    if job.prediction_pkl.is_file():
                        predict_seconds[job.ckpt.name] = elapsed
                        score_queue.append((job, elapsed))
                        resident_pending.remove(job)
                        print(f"[{job.ckpt_idx}/{len(jobs)}] RESIDENT PREDICT pkl ready {job.ckpt.name} elapsed={elapsed:.1f}s", flush=True)

                if rc != 0 or resident_pending:
                    missing_names = ", ".join(job.ckpt.name for job in resident_pending)
                    error = f"return_code={rc}, missing_predictions=[{missing_names}], log={state.log_file}"
                    for job in resident_pending:
                        upsert_result(
                            EvalResult(
                                ckpt_path=job.ckpt,
                                ckpt_name=job.ckpt.name,
                                ckpt_val_loss=_extract_val_loss_from_name(job.ckpt),
                                predict_seconds=elapsed,
                                score_seconds=None,
                                average_diversity=None,
                                prediction_pkl=job.prediction_pkl,
                                eval_output_dir=job.eval_dir,
                                result_csv=None,
                                average_valid=None,
                                average_score=None,
                                successful_scenarios=None,
                                failed_scenarios=None,
                                status="predict_failed",
                                error_message=error,
                            )
                        )
                    resident_pending.clear()
                    print(f"RESIDENT PREDICT failed elapsed={elapsed:.1f}s log={state.log_file}", flush=True)
                else:
                    print(f"RESIDENT PREDICT done elapsed={elapsed:.1f}s", flush=True)

        if active_predict is not None and active_predict.kind != "resident_predict" and active_predict.proc.poll() is not None:
            state = active_predict
            rc, elapsed = _finish_process(state)
            active_predict = None
            progressed = True
            predict_seconds[state.job.ckpt.name] = elapsed
            if rc != 0 or not state.job.prediction_pkl.is_file():
                upsert_result(
                    EvalResult(
                        ckpt_path=state.job.ckpt,
                        ckpt_name=state.job.ckpt.name,
                        ckpt_val_loss=_extract_val_loss_from_name(state.job.ckpt),
                        predict_seconds=elapsed,
                        score_seconds=None,
                        average_diversity=None,
                        prediction_pkl=state.job.prediction_pkl,
                        eval_output_dir=state.job.eval_dir,
                        result_csv=None,
                        average_valid=None,
                        average_score=None,
                        successful_scenarios=None,
                        failed_scenarios=None,
                        status="predict_failed",
                        error_message=f"return_code={rc}, log={state.log_file}",
                    )
                )
                print(f"[{state.job.ckpt_idx}/{len(jobs)}] PREDICT failed {state.job.ckpt.name}", flush=True)
            else:
                score_queue.append((state.job, elapsed))
                print(f"[{state.job.ckpt_idx}/{len(jobs)}] PREDICT done {state.job.ckpt.name} elapsed={elapsed:.1f}s", flush=True)
            if pending_predictions:
                active_predict = start_prediction(pending_predictions.pop(0))

        while score_queue and len(active_scores) < config.score_concurrency:
            job, pred_elapsed = score_queue.pop(0)
            if pred_elapsed is not None:
                predict_seconds[job.ckpt.name] = pred_elapsed
            start_score(job)
            progressed = True

        for state in list(active_scores):
            if state.proc.poll() is None:
                continue
            rc, elapsed = _finish_process(state)
            active_scores.remove(state)
            progressed = True
            csv_path = _find_latest_csv(state.job.eval_dir)
            pred_elapsed = predict_seconds.get(state.job.ckpt.name)
            base_kwargs = dict(
                ckpt_path=state.job.ckpt,
                ckpt_name=state.job.ckpt.name,
                ckpt_val_loss=_extract_val_loss_from_name(state.job.ckpt),
                predict_seconds=pred_elapsed,
                score_seconds=elapsed,
                prediction_pkl=state.job.prediction_pkl,
                eval_output_dir=state.job.eval_dir,
                result_csv=csv_path,
            )
            if rc != 0 or csv_path is None:
                upsert_result(
                    EvalResult(
                        **base_kwargs,
                        average_diversity=None,
                        average_valid=None,
                        average_score=None,
                        successful_scenarios=None,
                        failed_scenarios=None,
                        status="score_failed",
                        error_message=f"return_code={rc}, log={state.log_file}",
                    )
                )
                print(f"[{state.job.ckpt_idx}/{len(jobs)}] SCORE failed {state.job.ckpt.name}", flush=True)
            else:
                try:
                    avg_valid, avg_score, avg_diversity, succ, fail = _read_average_row(csv_path)
                    upsert_result(
                        EvalResult(
                            **base_kwargs,
                            average_diversity=avg_diversity,
                            average_valid=avg_valid,
                            average_score=avg_score,
                            successful_scenarios=succ,
                            failed_scenarios=fail,
                            status="ok",
                            error_message="",
                        )
                    )
                    diversity_msg = "NA" if avg_diversity is None else f"{avg_diversity:.6f}"
                    print(
                        f"[{state.job.ckpt_idx}/{len(jobs)}] SCORE done {state.job.ckpt.name} "
                        f"score={avg_score:.6f} D={diversity_msg} valid={avg_valid} success={succ} failed={fail} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    upsert_result(
                        EvalResult(
                            **base_kwargs,
                            average_diversity=None,
                            average_valid=None,
                            average_score=None,
                            successful_scenarios=None,
                            failed_scenarios=None,
                            status="parse_failed",
                            error_message=str(exc),
                        )
                    )
                    print(f"[{state.job.ckpt_idx}/{len(jobs)}] SCORE parse failed {state.job.ckpt.name}: {exc}", flush=True)

        if progressed:
            _write_all_summaries(
                legacy_summary_csv,
                legacy_summary_md,
                oracle_summary_csv,
                oracle_summary_md,
                results,
            )

        if active_predict is None and not pending_predictions and not resident_pending and not score_queue and not active_scores:
            break

        time.sleep(args.poll_interval)

    _write_all_summaries(
        legacy_summary_csv,
        legacy_summary_md,
        oracle_summary_csv,
        oracle_summary_md,
        results,
    )

    for result in results:
        if result.status not in {"ok", "skipped_existing"}:
            continue
        if result.average_diversity is not None or result.result_csv is None or not result.prediction_pkl.is_file():
            continue
        try:
            result.average_diversity = _compute_diversity_for_csv(
                args.python_exe, diversity_script, result.prediction_pkl, result.result_csv
            )
            print(f"DIVERSITY done {result.ckpt_name} D={result.average_diversity:.6f}", flush=True)
        except Exception as exc:
            print(f"DIVERSITY failed {result.ckpt_name}: {exc}", flush=True)
        _write_all_summaries(
            legacy_summary_csv,
            legacy_summary_md,
            oracle_summary_csv,
            oracle_summary_md,
            results,
        )

    failed = [result for result in results if result.status not in {"ok", "skipped_existing"}]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
