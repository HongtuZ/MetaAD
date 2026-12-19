"""TD3+BC on 2-second waypoint actions with a pessimistic ensemble TD target."""

import hashlib
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch import nn

from lead.config import load_lead_config
from lead.policy.transfuser.network.meta_planning_decoder import MetaPlanningDecoder
from lead.policy.transfuser.network.planning_decoder import encode_two_hot
from lead.policy.transfuser.network.radar_detector import RadarDetector

DEFAULT_INITIAL = (
    Path(__file__).resolve().parents[5]
    / "checkpoints/resnet34_v1.5.0/seed0/model_0030.pth"
)
META_MODULES = (
    "task_context_encoder",
    "dynamic_decoder",
    "task_projection",
    "task_token_norm",
    "scene_projection",
    "scene_classifier",
    "scenario_classifier",
)


def load_planner_weights(actor, state):
    # A plain TransFuser policy has no meta encoder or auxiliary classifiers.
    # Only accept either the complete meta extension or none of it.
    shared = {
        k: v
        for k, v in state.items()
        if k.startswith(("planning_decoder.", "radar_detector."))
    }
    meta = {
        k
        for k in actor.state_dict()
        if k.startswith(tuple(f"planning_decoder.{name}." for name in META_MODULES))
    }
    missing, unexpected = actor.load_state_dict(shared, strict=False)
    if unexpected or (missing and set(missing) != meta):
        raise ValueError(
            f"Incompatible initial planner: missing={missing}, unexpected={unexpected}"
        )
    return len(shared), len(missing)


def load_actor(root: Path, manifest, history, initial=DEFAULT_INITIAL):
    path = root / "init"
    raw = yaml.safe_load((path / "config.yaml").read_text())
    c = raw["policy"]["transfuser"]
    vision = manifest.get("vision_only", False)
    if vision:
        if (
            not c["LTF"]
            or c["use_radar_detection"]
            or raw["expert"]["sensor_rig"]["use_radars"]
        ):
            raise ValueError("Incompatible vision-only sensor configuration")
        c.update(
            merge_radar_into_lidar=False,
            duplicate_radar_near_ego=False,
            is_pretraining=False,
            needs_planning_targets=True,
        )
    c.update(
        use_planning_decoder=True,
        use_meta_planning_decoder=True,
        meta_use_scene_context=True,
        meta_stream_training=True,
        use_semantic=False,
        use_depth=False,
        meta_history_length=history,
        posttrain_cache="",
        frozen_bev_cache="",
        freeze_backbone=True,
    )
    cfg = load_lead_config(loaded_config=raw, raise_on_unknown_key=False)
    state = torch.load(initial, map_location="cpu", weights_only=True)
    # These two image heads are disabled in cached post-training and inference.
    state = {
        k: v
        for k, v in state.items()
        if not k.startswith(("semantic_decoder.", "depth_decoder."))
    }
    digest = hashlib.sha256()
    for k, v in sorted(state.items()):
        if k.startswith("backbone."):
            digest.update(k.removeprefix("backbone.").encode())
            digest.update(v.contiguous().reshape(-1).view(torch.uint8).numpy())
    if digest.hexdigest() != manifest["backbone_sha256"]:
        raise ValueError("Cached BEV and policy backbone do not match")
    actor = Actor(cfg)
    if vision and not any(
        k.startswith(("planning_decoder.", "radar_detector.")) for k in state
    ):
        if (
            hashlib.sha256(Path(initial).read_bytes()).hexdigest()
            != manifest["initial_sha256"]
        ):
            raise ValueError("Unexpected vision pretraining weights")
        actor.initialization_counts = (0, len(actor.state_dict()))
    else:
        actor.initialization_counts = load_planner_weights(actor, state)
    return actor, cfg, state


class Actor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.planning_decoder = MetaPlanningDecoder(512, cfg)
        self.radar_detector = (
            RadarDetector(512, cfg).requires_grad_(False).eval()
            if cfg.policy.transfuser.use_radar_detection
            else None
        )

    def train(self, mode=True):
        super().train(mode)
        if self.radar_detector is not None:
            self.radar_detector.eval()
        return self

    def forward(self, data):
        bev = data["cached_bev"]
        features, radar = (
            self.radar_detector(bev, data)
            if self.radar_detector is not None
            else (None, None)
        )
        aux = {}
        route, wp, speed, _ = self.planning_decoder(
            bev,
            features,
            radar,
            data,
            {},
            auxiliary_losses=aux if self.training else None,
        )
        return wp.float(), route.float(), speed.float(), aux

    @torch.no_grad()
    def critic_state(self, data):
        dec = self.planning_decoder
        z, _ = dec.encode_history(
            dec.build_states(data), data["history_actions"], data["history_mask"]
        )
        return torch.cat(
            (
                data["scene_features"][:, -1].float(),
                data["history_states"][:, -1],
                z[:, -1],
            ),
            -1,
        )

    def supervision(self, outputs, batch):
        _, route, speed, aux = outputs
        dec = self.planning_decoder
        cfg = dec.config
        speed_label = encode_two_hot(
            batch["target_speed"], dec.target_speed_classes, brake=batch["brake"].bool()
        )
        return (
            F.l1_loss(route, batch["route"])
            + F.l1_loss(route[:, -1], batch["route"][:, -1])
            + F.cross_entropy(speed, speed_label)
            + cfg.meta_dynamic_loss_weight * aux["loss_meta_dynamic"]
            + cfg.meta_focal_loss_weight * aux["loss_meta_focal"]
            + cfg.meta_scene_loss_weight * aux["loss_meta_scene"]
            + cfg.meta_scenario_loss_weight * aux["loss_meta_scenario"]
        )


class Ensemble(nn.Module):
    def __init__(self, state_dim, heads=5, hidden=256):
        super().__init__()
        if heads < 2:
            raise ValueError("LCB requires multiple critics")
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(state_dim + 16, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
            for _ in range(heads)
        )

    def forward(self, state, action):
        # Normalise BEV and absolute waypoint metres separately. Retain lateral precision.
        scene = F.layer_norm(state[:, :2048], (2048,))
        a = action.flatten(1) / 10.0
        x = torch.cat((scene, state[:, 2048:], a), -1)
        return torch.cat([head(x) for head in self.heads], -1).float()


def lower_bound(q, beta):
    return q.mean(-1) - beta * q.std(-1, unbiased=False)


def waypoint_penalty(action, expert, weight):
    """ReBRAC divergence averaged over the 8 x 2 coordinates in metres."""
    return weight * (action.float() - expert.float()).square().mean(dim=(-2, -1))


def backup(reward, terminated, truncated, q, gamma, beta, bootstrap_truncated=False, *, penalty=0.0):
    stop = terminated if bootstrap_truncated else terminated | truncated
    return reward + gamma * (lower_bound(q, beta) - penalty).masked_fill(stop, 0.0)


def actor_loss(pred, label, values, alpha, bc_weight=1.0):
    bc = F.mse_loss(pred, label)
    magnitude = values.detach().abs().mean()
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(magnitude)
        magnitude.div_(dist.get_world_size())
    scale = alpha / magnitude.clamp_min(1e-3)
    return bc_weight * bc - scale * values.mean(), bc


@torch.no_grad()
def polyak(target, source, tau):
    for dst, src in zip(target.parameters(), source.parameters(), strict=True):
        if src.requires_grad:
            dst.lerp_(src, tau)
    for dst, src in zip(target.buffers(), source.buffers(), strict=True):
        dst.copy_(src)
