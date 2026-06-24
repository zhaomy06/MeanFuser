#!/usr/bin/env python3
"""Compute agent-trajectory diagnostics for a MeanFuser checkpoint.

This is intended for post-hoc analysis of existing checkpoints. It runs the
cached validation/train split once and reports the same agent metrics that are
logged during training after the diagnostics fields are added to the model loss.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

_DEVKIT_ROOT = Path(__file__).resolve().parents[2]
if str(_DEVKIT_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEVKIT_ROOT))

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.dataset import CacheOnlyDataset

CONFIG_PATH = "../../navsim/planning/script/config/training"
CONFIG_NAME = "default_training"


def _prepare_env() -> None:
    workspace = Path(os.environ.get("NAVSIM_WORKSPACE", "/data/zhaomy/code/navsim_workspace"))
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    os.environ.setdefault("NAVSIM_DEVKIT_ROOT", str(workspace / "MeanFuser"))
    os.environ.setdefault("NAVSIM_EXP_ROOT", str(workspace / "MeanFuser" / "exp"))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", "/data/xinyao/navsim_workspace/dataset")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", "/data/xinyao/navsim_workspace/dataset/maps")
    os.environ.setdefault("NAVSIM_CACHE_ROOT", str(workspace / "cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _to_float(value: torch.Tensor) -> float:
    return float(value.detach().float().cpu().item())


def _get_cfg_value(cfg: DictConfig, path: str, default: Any) -> Any:
    value = OmegaConf.select(cfg, path)
    return default if value is None else value


def _build_dataset(cfg: DictConfig, agent: AbstractAgent) -> CacheOnlyDataset:
    dataset_name = _get_cfg_value(cfg, "diagnostics.dataset", "val")
    if dataset_name == "train":
        log_names = cfg.train_logs
        is_training = True
    elif dataset_name == "val":
        log_names = cfg.val_logs
        is_training = False
    else:
        raise ValueError(f"Unsupported diagnostics.dataset={dataset_name!r}; expected 'train' or 'val'.")

    return CacheOnlyDataset(
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=log_names,
        is_training=is_training,
    )


def _write_outputs(output_dir: Path, ckpt_path: Path, summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{ckpt_path.stem}_agent_diagnostics.json"
    csv_path = output_dir / f"{ckpt_path.stem}_agent_diagnostics.csv"

    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(f"Diagnostics JSON: {json_path}")
    print(f"Diagnostics CSV:  {csv_path}")


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    _prepare_env()

    ckpt_path = Path(_get_cfg_value(cfg, "diagnostics.ckpt_path", ""))
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            "Set +diagnostics.ckpt_path=/path/to/checkpoint.ckpt to an existing checkpoint. "
            f"Got: {ckpt_path}"
        )

    device_arg = _get_cfg_value(cfg, "diagnostics.device", "cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    precision = str(_get_cfg_value(cfg, "diagnostics.precision", "16-mixed"))
    max_batches = int(_get_cfg_value(cfg, "diagnostics.max_batches", 0))
    output_dir = Path(_get_cfg_value(cfg, "diagnostics.output_dir", str(Path(cfg.output_dir) / "agent_diagnostics")))

    cfg.agent.checkpoint_path = str(ckpt_path)
    cfg.agent.max_epochs = cfg.trainer.params.max_epochs
    cfg.agent.config.output_dir = cfg.output_dir

    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    agent.eval()
    agent.to(device)

    dataset = _build_dataset(cfg, agent)
    dataloader = DataLoader(dataset, **cfg.dataloader.params, shuffle=False)

    totals = {
        "samples": 0.0,
        "selected_agents": 0.0,
        "valid_points": 0.0,
        "raw_l1_numerator": 0.0,
        "ade_numerator": 0.0,
        "fde_numerator": 0.0,
        "gate_sum": 0.0,
        "gate_abs_sum": 0.0,
        "gate_norm_sum": 0.0,
        "gate_batches": 0.0,
    }

    use_cuda_amp = device.type == "cuda" and precision in {"16-mixed", "bf16-mixed"}
    amp_dtype = torch.float16 if precision == "16-mixed" else torch.bfloat16

    with torch.inference_mode():
        for batch_idx, (features, targets) in enumerate(tqdm(dataloader, desc="agent diagnostics")):
            if max_batches > 0 and batch_idx >= max_batches:
                break

            features = _move_to_device(features, device)
            targets = _move_to_device(targets, device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda_amp):
                predictions = agent.forward(features, targets)
                loss_dict = agent.compute_loss(features, targets, predictions)

            batch_size = len(targets["trajectory"])
            selected_count = _to_float(loss_dict["agent_selected_count"])
            valid_point_count = _to_float(loss_dict["agent_valid_point_count"])
            raw_loss = _to_float(loss_dict["agent_raw_trajectory_loss"])
            ade = _to_float(loss_dict["agent_ade"])
            fde = _to_float(loss_dict["agent_fde"])

            totals["samples"] += batch_size
            totals["selected_agents"] += selected_count
            totals["valid_points"] += valid_point_count
            totals["raw_l1_numerator"] += raw_loss * valid_point_count * 2.0
            totals["ade_numerator"] += ade * valid_point_count
            totals["fde_numerator"] += fde * selected_count

            if "m2a_gate" in loss_dict:
                totals["gate_sum"] += _to_float(loss_dict["m2a_gate"])
                if "m2a_gate_abs_mean" in loss_dict:
                    totals["gate_abs_sum"] += _to_float(loss_dict["m2a_gate_abs_mean"])
                if "m2a_gate_norm" in loss_dict:
                    totals["gate_norm_sum"] += _to_float(loss_dict["m2a_gate_norm"])
                totals["gate_batches"] += 1.0

    valid_points = max(totals["valid_points"], 1.0)
    selected_agents = max(totals["selected_agents"], 1.0)
    summary = {
        "ckpt_path": str(ckpt_path),
        "dataset": _get_cfg_value(cfg, "diagnostics.dataset", "val"),
        "cache_path": str(cfg.cache_path),
        "num_samples": int(totals["samples"]),
        "agent_selected_count_total": totals["selected_agents"],
        "agent_selected_count_per_sample": totals["selected_agents"] / max(totals["samples"], 1.0),
        "agent_valid_point_count_total": totals["valid_points"],
        "agent_valid_point_count_per_sample": totals["valid_points"] / max(totals["samples"], 1.0),
        "agent_raw_trajectory_loss": totals["raw_l1_numerator"] / (valid_points * 2.0),
        "agent_ade": totals["ade_numerator"] / valid_points,
        "agent_fde": totals["fde_numerator"] / selected_agents,
        "m2a_gate": None if totals["gate_batches"] == 0 else totals["gate_sum"] / totals["gate_batches"],
        "m2a_gate_abs_mean": None
        if totals["gate_batches"] == 0
        else totals["gate_abs_sum"] / totals["gate_batches"],
        "m2a_gate_norm": None
        if totals["gate_batches"] == 0
        else totals["gate_norm_sum"] / totals["gate_batches"],
        "precision": precision,
        "device": str(device),
        "max_batches": max_batches,
    }

    print(json.dumps(summary, indent=2, sort_keys=True))
    _write_outputs(output_dir, ckpt_path, summary)


if __name__ == "__main__":
    main()
