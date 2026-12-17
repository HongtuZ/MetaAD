"""Complete, view-specific MetaPlanning samples in the standard LEAD cache store."""

import hashlib
import json

import torch

from lead.policy.transfuser.dataloader.frozen_bev import signature

CONTEXT = ("history_states", "history_actions", "history_mask", "scene_features")


def fingerprint(cfg, raster, digest):
    c, data = cfg.policy.transfuser, cfg.training.data
    fields = (
        "meta_history_ticks",
        "meta_camera_stride",
        "driving_history_length",
        "meta_use_scene_context",
        "use_planning_decoder",
        "use_meta_planning_decoder",
        "use_velocity",
        "use_target_point",
        "use_previous_target_point",
        "use_next_target_point",
        "target_point_pop_distance",
        "future_ego_pose_iterations",
        "smooth_route",
        "num_route_points_smoothing",
        "num_route_points_prediction",
        "use_radar_detection",
        "num_radar_points_per_sensor",
        "detect_boxes",
        "use_bev_semantic",
        "required_history_num_iterations",
        "future_window_num_iterations",
    )
    selection = (
        "py123d_log_names",
        "towns",
        "max_num_scenes",
        "num_chunks",
        "chunk_index",
        "shuffle_scenes",
    )
    # Format 1 uses 25 m/s and (200 m, 50 m) unless the store explicitly
    # records different scales. These constants are part of the file format.
    scales = [
        float(c.max_speed_mps),
        *(float(v) for xy in c.target_point_normalization_xy for v in xy),
    ]
    overrides = (
        {} if scales == [25.0, 200.0, 50.0] else {"history_scales": json.dumps(scales)}
    )
    return {
        **overrides,
        "posttrain_format": "1",
        "backbone_sha256": digest,
        "bev_signature": json.dumps(signature(cfg, raster), sort_keys=True),
        "radars": str(cfg.expert.sensor_rig.num_radar_sensors),
        **{k: str(getattr(c, k)) for k in fields},
        **{k: str(getattr(data, k)) for k in selection},
    }


def index_digest(names, logs, times):
    h = hashlib.sha256()
    for a in (names, logs, times):
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def pack_features(row):
    # Both tensors originate from the BF16 frozen store. NumPy has no BF16.
    for key in ("cached_bev", "scene_features"):
        row[key] = row[key].bfloat16().contiguous().view(torch.uint16).numpy()


def unpack_features(row):
    row["scene_features"] = (
        torch.from_numpy(row["scene_features"]).view(torch.bfloat16).float()
    )
    if "cached_bev" in row:
        row["cached_bev"] = torch.from_numpy(row["cached_bev"]).view(torch.bfloat16)
    return row
