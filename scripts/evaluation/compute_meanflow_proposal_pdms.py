#!/usr/bin/env python3
"""Score MeanFuser meanflow proposals with PDM score from saved prediction pickles."""

from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import pdm_score_full_v1
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator


DEFAULT_WORKSPACE = Path("/data/zhaomy/code/navsim_workspace")
DEFAULT_OUTPUT_DIR = (
    DEFAULT_WORKSPACE
    / "MeanFuser"
    / "exp"
    / "evaluation_meanfuser_new_0805"
    / "meanfuser_training_alignment_all_ckpt_pdms"
)
DEFAULT_PREDICTION_PKL = DEFAULT_OUTPUT_DIR / "epoch=00-val_loss=1.2691.pkl"
DEFAULT_METRIC_CACHE = DEFAULT_WORKSPACE / "cache" / "navtest_v1_metric_cache"

SCORE_COLUMNS = [f"proposal_{idx}_pdms" for idx in range(8)]
SUBMETRIC_NAMES = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
    "score",
]

_METRIC_CACHE_LOADER: Optional[MetricCacheLoader] = None
_SIMULATOR: Optional[PDMSimulator] = None
_SCORER: Optional[PDMScorer] = None


def _init_worker(metric_cache_path: str) -> None:
    global _METRIC_CACHE_LOADER, _SIMULATOR, _SCORER
    proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    _METRIC_CACHE_LOADER = MetricCacheLoader(Path(metric_cache_path))
    _SIMULATOR = PDMSimulator(proposal_sampling=proposal_sampling)
    _SCORER = PDMScorer(proposal_sampling=proposal_sampling, config=PDMScorerConfig())


def _finite_or_empty(value: float) -> str:
    value = float(value)
    return f"{value:.8f}" if math.isfinite(value) else ""


def _empty_score_row(token: str, error_message: str) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "token": token,
        "valid": False,
        "num_proposals": "",
        "num_valid_proposals": 0,
        "best_proposal_index": "",
        "best_pdms_score": "",
        "mean_pdms_score": "",
        "min_pdms_score": "",
        "std_pdms_score": "",
        "error_message": error_message,
    }
    row.update({column: "" for column in SCORE_COLUMNS})
    return row


def _score_one(task: Tuple[str, np.ndarray, bool]) -> Dict[str, Any]:
    token, proposals, include_submetrics = task
    assert _METRIC_CACHE_LOADER is not None
    assert _SIMULATOR is not None
    assert _SCORER is not None

    try:
        proposals = np.asarray(proposals, dtype=np.float32)
        if proposals.ndim != 3 or proposals.shape[1:] != (8, 3):
            raise ValueError(f"Expected pred_trajectorys_array shape [K, 8, 3], got {proposals.shape}")
        if proposals.shape[0] != 8:
            raise ValueError(f"Expected 8 proposals, got {proposals.shape[0]}")

        metric_cache = _METRIC_CACHE_LOADER.get_from_token(token)
        pdm_scores = pdm_score_full_v1(
            metric_cache=metric_cache,
            vocab_trajectories=proposals,
            future_sampling=_SIMULATOR.proposal_sampling,
            simulator=_SIMULATOR,
            scorer=_SCORER,
        )
        proposal_scores = np.asarray(pdm_scores[:, -1], dtype=np.float64)
        valid_mask = np.isfinite(proposal_scores)
        valid_scores = proposal_scores[valid_mask]
        if valid_scores.size == 0:
            raise ValueError("All proposal PDMS scores are non-finite")

        best_index = int(np.nanargmax(proposal_scores))
        row: Dict[str, Any] = {
            "token": token,
            "valid": True,
            "num_proposals": int(proposals.shape[0]),
            "num_valid_proposals": int(valid_scores.size),
            "best_proposal_index": best_index,
            "best_pdms_score": _finite_or_empty(proposal_scores[best_index]),
            "mean_pdms_score": _finite_or_empty(np.nanmean(proposal_scores)),
            "min_pdms_score": _finite_or_empty(np.nanmin(proposal_scores)),
            "std_pdms_score": _finite_or_empty(np.nanstd(proposal_scores)),
            "error_message": "",
        }
        row.update({column: _finite_or_empty(score) for column, score in zip(SCORE_COLUMNS, proposal_scores)})

        if include_submetrics:
            for proposal_idx in range(pdm_scores.shape[0]):
                for metric_idx, metric_name in enumerate(SUBMETRIC_NAMES):
                    row[f"proposal_{proposal_idx}_{metric_name}"] = _finite_or_empty(pdm_scores[proposal_idx, metric_idx])
        return row
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if os.environ.get("HYDRA_FULL_ERROR", "0") == "1":
            error = error + "\n" + traceback.format_exc()
        return _empty_score_row(token, error)


def _load_predictions(prediction_pkl: Path) -> Dict[str, Any]:
    with prediction_pkl.open("rb") as f:
        predictions = pickle.load(f)
    if not isinstance(predictions, dict):
        raise TypeError(f"Expected prediction pickle to contain a dict, got {type(predictions).__name__}")
    return predictions


def _build_tasks(predictions: Dict[str, Any], limit: int, include_submetrics: bool) -> List[Tuple[str, np.ndarray, bool]]:
    tasks: List[Tuple[str, np.ndarray, bool]] = []
    for token in sorted(predictions.keys()):
        prediction = predictions[token]
        if not isinstance(prediction, dict) or "pred_trajectorys_array" not in prediction:
            tasks.append((token, np.empty((0, 8, 3), dtype=np.float32), include_submetrics))
        else:
            tasks.append((token, np.asarray(prediction["pred_trajectorys_array"], dtype=np.float32), include_submetrics))
        if limit > 0 and len(tasks) >= limit:
            break
    return tasks


def _fieldnames(include_submetrics: bool) -> List[str]:
    names = [
        "token",
        "valid",
        "num_proposals",
        "num_valid_proposals",
        *SCORE_COLUMNS,
        "best_proposal_index",
        "best_pdms_score",
        "mean_pdms_score",
        "min_pdms_score",
        "std_pdms_score",
        "error_message",
    ]
    if include_submetrics:
        names.extend(f"proposal_{idx}_{metric}" for idx in range(8) for metric in SUBMETRIC_NAMES)
    return names


def _write_csv(output_csv: Path, rows: Iterable[Dict[str, Any]], include_submetrics: bool) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames(include_submetrics)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute PDM scores for the 8 MeanFuser meanflow proposal trajectories.")
    parser.add_argument("--prediction-pkl", type=Path, default=DEFAULT_PREDICTION_PKL, help="Prediction pickle with pred_trajectorys_array.")
    parser.add_argument("--metric-cache-path", type=Path, default=DEFAULT_METRIC_CACHE, help="NAVSIM metric cache, e.g. navtest_v1_metric_cache.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Output CSV path. Defaults to <prediction_stem>_meanflow_proposal_pdms.csv.")
    parser.add_argument("--workers", type=int, default=16, help="Number of CPU worker processes.")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit. 0 means all scenes.")
    parser.add_argument("--include-submetrics", action="store_true", help="Also write the six PDM submetrics for every proposal.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    prediction_pkl = args.prediction_pkl.resolve()
    metric_cache_path = args.metric_cache_path.resolve()
    output_csv = args.output_csv
    if output_csv is None:
        output_csv = prediction_pkl.with_name(f"{prediction_pkl.stem}_meanflow_proposal_pdms.csv")
    output_csv = output_csv.resolve()

    if not prediction_pkl.is_file():
        raise FileNotFoundError(f"Prediction pickle not found: {prediction_pkl}")
    if not metric_cache_path.is_dir():
        raise FileNotFoundError(f"Metric cache directory not found: {metric_cache_path}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    predictions = _load_predictions(prediction_pkl)
    tasks = _build_tasks(predictions, args.limit, args.include_submetrics)
    print(f"Prediction pkl: {prediction_pkl}", flush=True)
    print(f"Metric cache:   {metric_cache_path}", flush=True)
    print(f"Output csv:     {output_csv}", flush=True)
    print(f"Scenes:         {len(tasks)}", flush=True)
    print(f"Workers:        {args.workers}", flush=True)

    rows_by_token: Dict[str, Dict[str, Any]] = {}
    if args.workers == 1:
        _init_worker(str(metric_cache_path))
        for task in tqdm(tasks, desc="Scoring proposals"):
            row = _score_one(task)
            rows_by_token[row["token"]] = row
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(metric_cache_path),)) as executor:
            futures = [executor.submit(_score_one, task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Scoring proposals"):
                row = future.result()
                rows_by_token[row["token"]] = row

    rows = [rows_by_token[token] for token, _, _ in tasks]
    _write_csv(output_csv, rows, args.include_submetrics)

    valid_count = sum(bool(row.get("valid")) for row in rows)
    print(f"Done. valid={valid_count}/{len(rows)} output={output_csv}", flush=True)
    return 0 if valid_count == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())