import pytorch_lightning as pl
import torch
from torch import Tensor
from typing import Dict, Tuple
from navsim.common.dataclasses import Trajectory
from navsim.agents.abstract_agent import AbstractAgent
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


class AgentLightningModule(pl.LightningModule):
    """Pytorch lightning wrapper for learnable agent."""

    def __init__(self, agent: AbstractAgent):
        """
        Initialise the lightning module wrapper.
        :param agent: agent interface in NAVSIM
        """
        super().__init__()
        self.agent = agent

    def _step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], logging_prefix: str) -> Tensor:
        """
        Propagates the model forward and backwards and computes/logs losses and metrics.
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param logging_prefix: prefix where to log step
        :return: scalar loss
        """
        features, targets = batch
        # features["camera_feature"]      list 长度 1
        # features["camera_feature"][0]   [8, 3, 256, 1024]
        # features["status_feature"]      list 长度 1
        # features["status_feature"][0]   [8, 8]
        # features["lidar_feature"]       [8, 1, 256, 256]
        # targets["trajectory"]        [8, 8, 3]
        # targets["agent_states"]      [8, 30, 5]
        # targets["agent_labels"]      [8, 30]
        # targets["bev_semantic_map"]  [8, 128, 256]
        prediction = self.agent.forward(features, targets)
        # prediction["encoder_output"]    dict
        # prediction["pred_diff_traj"]    [8, 8, 8, 4]
        # prediction["pred_trajectorys"]  [8, 8, 8, 3]
        # prediction["trajectory"]        [8, 8, 3]
        # prediction["diff_trajectory"]   [8, 8, 4]
        loss_dict = self.agent.compute_loss(features, targets, prediction)
        
        return loss_dict

    def training_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int) -> Tensor:
        """
        Step called on training samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        loss_dict = self._step(batch, "train")
        for k, v in loss_dict.items():
            if v is not None:
                self.log(f"train_{k}", v, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True, batch_size=len(batch[0]))
        
        return loss_dict['loss']

    def validation_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int):
        """
        Step called on validation samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        loss_dict = self._step(batch, "val")
        for k, v in loss_dict.items():
            if v is not None:
                self.log(f"val_{k}", v, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=len(batch[0]))
        
        return loss_dict["loss"]

    def configure_optimizers(self):
        """Inherited, see superclass."""
        return self.agent.get_optimizers()

    def predict_step(
            self,
            batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]],
            batch_idx: int
    ):
        features, targets = batch
        self.agent.eval()
        with torch.no_grad():
            predictions = self.agent.forward(features, targets)
            pred_trajectorys = predictions["trajectory"]
            all_proposals = predictions["pred_trajectorys"]
            scores = predictions.get("scores")
            score_diagnostics = {}
            if scores is not None:
                score_diagnostics["score_argmax_index"] = scores.argmax(dim=1)
                score_diagnostics["scores_array"] = scores

        tokens = targets['token']
        result = {}

        if pred_trajectorys[0].shape[0] == 40:
            interval_length = 0.1
        else:
            interval_length = 0.5

        diagnostics = {key: value.cpu().numpy() for key, value in score_diagnostics.items()}

        for idx, (pred_trajectory, token, proposals, gt_trajectory) in enumerate(zip(
                pred_trajectorys.cpu().numpy(),
                tokens,
                all_proposals.cpu().numpy(),
                targets['trajectory'].cpu().numpy(),
        )):
            
            result[token] = {
                "trajectory": Trajectory(pred_trajectory, TrajectorySampling(time_horizon=4, interval_length=interval_length)),
                "pred_trajectorys_array": proposals,
                "gt_trajectory": Trajectory(gt_trajectory, TrajectorySampling(time_horizon=4, interval_length=interval_length)),
                } 
            for key, value in diagnostics.items():
                result[token][key] = value[idx]
        return result
