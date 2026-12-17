"""Reward-free UNICORN-SS context learning for supervised TransFuser planning."""

import torch
import torch.nn.functional as F
from torch import nn

from lead.api.abstract_policy import TaskLosses
from lead.common.constants import SCENARIO_TYPES
from lead.config import LeadConfig
from lead.policy.transfuser.dataloader.sample import (
    SCENE_LABELS,
    TransfuserForwardBatch,
)
from lead.policy.transfuser.network.planning_decoder import PlanningDecoder


def focal_metric_loss(
    task_z: torch.Tensor,
    trajectory_id: torch.Tensor,
    valid: torch.Tensor,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    """FOCAL distance metric loss over valid window embeddings [B, W, D].

    Compare each unordered pair once, using trajectory IDs as task labels.
    The two groups are averaged separately.
    See https://github.com/LanqingLi1993/FOCAL-latest/blob/main/train_offline_FOCAL.py
    """
    embeddings = task_z.flatten(0, 1).float()
    ids = trajectory_id[:, None].expand_as(valid).flatten()
    mask = valid.flatten()
    pairs = (mask[:, None] & mask[None, :]).triu(diagonal=1)
    same = ids[:, None] == ids[None, :]
    positive, negative = pairs & same, pairs & ~same

    # Avoid materializing [B*W, B*W, D] differences.
    mse = torch.cdist(embeddings, embeddings).square() / embeddings.shape[-1]
    attraction = (mse + epsilon).sqrt()
    repulsion = (mse + 100 * epsilon).reciprocal()
    pos_loss = (attraction * positive).sum() / (positive.sum() + epsilon)
    neg_loss = (repulsion * negative).sum() / (negative.sum() + epsilon)
    return pos_loss + neg_loss


class MetaPlanningDecoder(PlanningDecoder):
    """The original queries attend to a single additional context token."""

    def __init__(self, input_bev_channels: int, lead_config: LeadConfig) -> None:
        super().__init__(input_bev_channels, lead_config)
        state_dim = self.config.meta_state_dim
        latent_dim = self.config.meta_latent_dim
        hidden = self.config.transfuser_token_dim
        if min(state_dim, latent_dim, self.config.meta_history_length) < 1:
            raise ValueError(
                "Meta planning needs a state, a latent and a history window"
            )
        action_dim = 3
        if self.config.meta_use_scene_context:
            dim = self.config.meta_sensor_dim
            if dim < 2:
                raise ValueError("meta_sensor_dim must be at least 2")
            self.scene_projection = nn.Sequential(
                nn.Linear(4 * input_bev_channels, dim, bias=False),
                nn.LayerNorm(dim, elementwise_affine=False),
            )
            self.scene_classifier = nn.Linear(latent_dim, len(SCENE_LABELS))
            self.scenario_classifier = nn.Linear(latent_dim, len(SCENARIO_TYPES))
        self.task_context_encoder = nn.Sequential(
            nn.Linear(2 * state_dim + action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
            nn.Tanh(),
        )
        self.dynamic_decoder = nn.Sequential(
            nn.Linear(state_dim + latent_dim + action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, state_dim),
        )
        self.task_projection = nn.Linear(latent_dim, hidden, bias=False)
        self.task_token_norm = nn.LayerNorm(hidden)

    def build_states(self, data: TransfuserForwardBatch) -> torch.Tensor:
        """Use the latest fused BEV available at each ego tick."""
        ego = data["history_states"]
        if not self.config.meta_use_scene_context:
            return ego
        scene = self.scene_projection(data["scene_features"])
        if scene.shape[:2] != ego.shape[:2]:
            raise ValueError("Each 4 Hz ego state needs one aligned BEV capture")
        return torch.cat((ego, scene), dim=-1)

    def encode_history(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Infer context at every state, including the empty initial context.

        task_z[:, i] pools at most H completed transitions strictly before i.
        It may include state i, but never the action at i or state i+1.
        """
        window = self.config.meta_history_length
        transitions = torch.cat((states[:, :-1], actions, states[:, 1:]), dim=-1)
        transitions = transitions.masked_fill(~valid[..., None], 0)
        z = (
            self.task_context_encoder(transitions)
            .float()
            .masked_fill(~valid[..., None], 0)
        )
        # Left padding aligns each window's exclusive end with its state index.
        sums = F.pad(z, (0, 0, window, 0)).unfold(1, window, 1).sum(-1)
        counts = F.pad(valid, (window, 0)).unfold(1, window, 1).sum(-1)
        return sums / counts.clamp_min(1)[..., None], counts > 0

    def _auxiliary_objective(
        self, data: TransfuserForwardBatch, losses: TaskLosses
    ) -> None:
        # Each row is a separate complete clip, including its own initial state.
        aux: TransfuserForwardBatch = {"history_states": data["aux_states"]}
        if self.config.meta_use_scene_context:
            aux["scene_features"] = data["aux_scene_features"]
        states = self.build_states(aux)
        actions = data["aux_actions"]
        valid = data["aux_mask"]
        z, seen = self.encode_history(states, actions, valid)
        inputs = torch.cat((states[:, :-1], z[:, :-1], actions), dim=-1)
        prediction = self.dynamic_decoder(inputs)
        error = (prediction.float() - states[:, 1:].detach()).square().mean(dim=-1)
        supervised = valid & seen[:, :-1]
        losses["loss_meta_dynamic"] = error.masked_fill(
            ~supervised, 0
        ).sum() / supervised.sum().clamp_min(1)
        losses["loss_meta_focal"] = focal_metric_loss(
            z[:, -1:], data["aux_task_id"], seen[:, -1:]
        )

    def _planning_memory(
        self,
        context: torch.Tensor,
        data: TransfuserForwardBatch,
        auxiliary_losses: TaskLosses | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = data["history_mask"]
        if valid.shape != (context.shape[0], self.config.meta_history_length):
            raise ValueError("Expected one context window per planning sample")
        task_z, has_context = self.encode_history(
            self.build_states(data), data["history_actions"], valid
        )
        if self.training and auxiliary_losses is not None:
            self._auxiliary_objective(data, auxiliary_losses)
            if self.config.meta_use_scene_context and "scene_targets" in data:
                # Expert annotations only supervise the latest window. They
                # never enter the state, transition encoder or planning query.
                targets = data["scene_targets"]
                known = (targets >= 0) & has_context[:, -1:]
                logits = self.scene_classifier(task_z[:, -1]).float()
                bce = F.binary_cross_entropy_with_logits(
                    logits,
                    targets.masked_fill(~known, 0),
                    reduction="none",
                )
                auxiliary_losses["loss_meta_scene"] = bce.masked_fill(
                    ~known, 0
                ).sum() / known.sum().clamp_min(1)

            if self.config.meta_use_scene_context and "active_scenario_id" in data:
                labels = data["active_scenario_id"].masked_fill(~has_context[:, -1], -1)
                scenario_logits = self.scenario_classifier(task_z[:, -1]).float()
                ce = F.cross_entropy(
                    scenario_logits, labels, ignore_index=-1, reduction="sum"
                )
                auxiliary_losses["loss_meta_scenario"] = ce / (
                    labels >= 0
                ).sum().clamp_min(1)

        # Preserve the separation between planning and representation gradients.
        token = self.task_token_norm(self.task_projection(task_z[:, -1:].detach()))
        memory = torch.cat((context, token.to(context)), dim=1)
        mask = F.pad(~has_context[:, -1:], (context.shape[1], 0), value=False)
        return memory, mask
