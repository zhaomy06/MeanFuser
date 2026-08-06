#!/usr/bin/env python3
"""Compute MeanFuser multimodal diversity D from saved prediction pickles.

D follows the MeanFuser paper definition:
    D = 1 - mean_t Area(intersection_k bbox[k, t]) / Area(union_k bbox[k, t])
where bbox[k, t] is the ego vehicle box for proposal k at future timestep t.
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from shapely.ops import unary_union

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    coords_array_to_polygon_array,
    state_array_to_coords_array,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex


def _load_tokens(tokens_file: Optional[Path]) -> Optional[set[str]]:
    if tokens_file is None:
        return None
    with tokens_file.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")}


def _proposal_states(proposals: np.ndarray) -> np.ndarray:
    proposals = np.asarray(proposals, dtype=np.float64)
    if proposals.ndim != 3 or proposals.shape[-1] < 3:
        raise ValueError(f"Expected proposals with shape [K, T, >=3], got {proposals.shape}")

    states = np.zeros((*proposals.shape[:2], StateIndex.size()), dtype=np.float64)
    states[..., StateIndex.X] = proposals[..., 0]
    states[..., StateIndex.Y] = proposals[..., 1]
    states[..., StateIndex.HEADING] = proposals[..., 2]
    return states


def _scene_diversity(proposals: np.ndarray) -> Dict[str, Any]:
    states = _proposal_states(proposals)
    num_modes, num_steps, _ = states.shape
    if num_modes == 0 or num_steps == 0:
        raise ValueError(f"Expected non-empty proposals, got {states.shape}")

    coords = state_array_to_coords_array(states, get_pacifica_parameters())
    polygons = coords_array_to_polygon_array(coords)

    ious: List[float] = []
    for time_idx in range(num_steps):
        time_polygons = [polygons[mode_idx, time_idx] for mode_idx in range(num_modes)]
        union = unary_union(time_polygons)
        union_area = float(union.area)
        if union_area <= 0.0 or not math.isfinite(union_area):
            raise ValueError(f"Invalid union area at timestep {time_idx}: {union_area}")

        intersection = time_polygons[0]
        for polygon in time_polygons[1:]:
            intersection = intersection.intersection(polygon)
            if intersection.is_empty:
                break
        ious.append(float(intersection.area) / union_area)

    mean_iou = float(np.mean(ious))
    return {
        "D": float(1.0 - mean_iou),
        "mean_iou": mean_iou,
        "num_modes": int(num_modes),
        "num_steps": int(num_steps),
        "valid": True,
        "error_message": "",
    }


def compute_diversity_rows(predictions: Dict[str, Any], tokens: Optional[Iterable[str]] = None) -> pd.DataFrame:
    token_filter = set(tokens) if tokens is not None else None
    rows: List[Dict[str, Any]] = []

    for token, prediction in predictions.items():
        if token_filter is not None and token not in token_filter:
            continue
        row: Dict[str, Any] = {"token": token}
        try:
            proposals = prediction.get("pred_trajectorys_array", None)
            if proposals is None:
                raise KeyError("missing pred_trajectorys_array")
            row.update(_scene_diversity(proposals))
        except Exception as exc:
            row.update(
                {
                    "D": np.nan,
                    "mean_iou": np.nan,
                    "num_modes": np.nan,
                    "num_steps": np.nan,
                    "valid": False,
                    "error_message": str(exc),
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["token", "D", "mean_iou", "num_modes", "num_steps", "valid", "error_message"])
    return df.sort_values("token", kind="stable").reset_index(drop=True)


def _append_average_row(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df[df["token"] != "average"].copy()
    valid_df = df[df["valid"].astype(bool)]
    average_row: Dict[str, Any] = {"token": "average", "valid": bool(df["valid"].astype(bool).all())}
    for column in df.columns:
        if column in {"token", "valid", "error_message"}:
            continue
        average_row[column] = pd.to_numeric(valid_df[column], errors="coerce").mean(skipna=True)
    average_row["error_message"] = ""
    return pd.concat([df, pd.DataFrame([average_row])], ignore_index=True)


def _merge_into_pdms_csv(pdms_csv: Path, diversity_df: pd.DataFrame) -> None:
    pdms_df = pd.read_csv(pdms_csv, index_col=0)
    pdms_body = pdms_df[pdms_df["token"] != "average"].copy()
    diversity_body = diversity_df[diversity_df["token"] != "average"][["token", "D"]].copy()

    merged = pdms_body.drop(columns=["D"], errors="ignore").merge(diversity_body, on="token", how="left")
    average_row = merged.drop(columns=["token", "valid"], errors="ignore").mean(numeric_only=True, skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = merged["valid"].astype(bool).all() if "valid" in merged else False
    merged = pd.concat([merged, pd.DataFrame([average_row])], ignore_index=True)

    columns = [column for column in merged.columns if column != "D"]
    if "D" in merged.columns:
        columns.append("D")
    merged = merged[columns]
    merged.to_csv(pdms_csv)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute multimodal diversity D from a MeanFuser prediction pickle.")
    parser.add_argument("--prediction-pkl", type=Path, required=True, help="Prediction pickle containing pred_trajectorys_array.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional standalone diversity CSV output path.")
    parser.add_argument("--pdms-csv", type=Path, default=None, help="Optional PDMS CSV to update in place with a final D column.")
    parser.add_argument("--tokens-file", type=Path, default=None, help="Optional file with one token per line.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    with args.prediction_pkl.open("rb") as f:
        predictions = pickle.load(f)

    tokens = _load_tokens(args.tokens_file)
    diversity_df = compute_diversity_rows(predictions, tokens=tokens)
    diversity_df = _append_average_row(diversity_df)

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        diversity_df.to_csv(args.output_csv)

    if args.pdms_csv is not None:
        _merge_into_pdms_csv(args.pdms_csv, diversity_df)

    if args.output_csv is None and args.pdms_csv is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(diversity_df.columns))
        writer.writeheader()
        writer.writerows(diversity_df.to_dict("records"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
