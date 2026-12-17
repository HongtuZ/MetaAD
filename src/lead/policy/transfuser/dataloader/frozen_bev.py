"""Immutable per-recording BF16 features, keyed by timestamp and sensor view."""

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import torch

from lead.api.py123d_log_api import NORMAL_SENSOR_VIEW, PERTURBATED_SENSOR_VIEW
from lead.config import LeadConfig

VIEWS = (NORMAL_SENSOR_VIEW, PERTURBATED_SENSOR_VIEW)


def backbone_digest(backbone: torch.nn.Module) -> str:
    """Include BatchNorm buffers and the top-down pyramid, independent of file layout."""
    digest = hashlib.sha256()
    for name, tensor in sorted(backbone.state_dict().items()):
        digest.update(name.encode())
        digest.update(
            tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        )
    return digest.hexdigest()


def signature(config: LeadConfig, raster: dict[str, str]) -> dict:
    c = config.policy.transfuser
    data = config.training.data
    return {
        "format": 1,
        "dtype": "bfloat16",
        "root": str(Path(data.py123d_data_root).resolve()),
        "split": data.py123d_split,
        "raster": raster,
        "views": list(VIEWS),
        "fps": config.expert.simulation.carla_fps,
        "backbone": {
            key: getattr(c, key)
            for key in (
                "image_architecture",
                "lidar_architecture",
                "norm_layers_in_fp32",
                "LTF",
                "upsample_mode",
                "block_exp",
                "n_layer",
                "n_head",
                "img_vert_anchors",
                "img_horz_anchors",
                "lidar_bev_grid_rows",
                "lidar_bev_grid_cols",
                "final_image_height",
                "final_image_width",
                "lidar_height_pixel",
                "lidar_width_pixel",
            )
        },
    }


def atomic_save(path: Path, value: dict) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(value, sort_keys=True, indent=2))
    else:
        torch.save(value, tmp)
    tmp.replace(path)


def shard_path(root: Path, log: str, view: str) -> Path:
    if view not in VIEWS or not log or Path(log).name != log:
        raise ValueError("Invalid frozen BEV key")
    return root / view / (log + ".pt")


class FrozenBEVStore:
    def __init__(self, root: Path, expected: dict):
        self.root = root
        manifest = root / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Frozen BEV build incomplete: {manifest}")
        meta = json.loads(manifest.read_text())
        if meta["signature"] != expected:
            raise ValueError("Frozen BEV configuration or dataset mismatch")
        self.digest = meta["backbone_sha256"]
        self._opened: OrderedDict[Path, dict] = OrderedDict()

    def verify(self, backbone: torch.nn.Module) -> None:
        if backbone_digest(backbone) != self.digest:
            raise ValueError("Frozen BEV checkpoint does not match the loaded backbone")

    def lookup(
        self,
        log: str,
        view: str,
        timestamp: int,
        length: int,
        *,
        pooled_only: bool = False,
    ) -> dict:
        path = shard_path(self.root, log, view)
        if path not in self._opened:
            data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            if (
                data["backbone_sha256"] != self.digest
                or data["log"] != log
                or data["view"] != view
            ):
                raise ValueError(f"Wrong frozen BEV shard: {path}")
            if len(self._opened) >= 64:
                self._opened.popitem(last=False)
            self._opened[path] = data
        data = self._opened[path]
        self._opened.move_to_end(path)
        times = data["times"]
        pos = int(torch.searchsorted(times, timestamp))
        if pos >= len(times) or int(times[pos]) != timestamp:
            raise KeyError(f"Missing frozen BEV anchor {log}/{view}/{timestamp}")
        # Take the continuous suffix only. Never wrap or interpolate missing observations.
        start = max(0, pos - length)
        valid = (
            times[start : pos + 1]
            == timestamp - torch.arange(pos - start, -1, -1) * 250_000
        )
        count = int(valid.flip(0).cumprod(0).sum())
        pool = data["pooled"]
        features = torch.zeros(length + 1, pool.shape[1])
        features[-count:] = pool[pos - count + 1 : pos + 1]
        out = {"scene_features": features, "valid_steps": count - 1}
        if not pooled_only:
            out["cached_bev"] = data["bev"][pos].clone()
        return out
