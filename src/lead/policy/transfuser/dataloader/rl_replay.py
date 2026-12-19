"""Standalone 4 Hz, route-local offline replay for MetaPlanning."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from lead.policy.transfuser.dataloader.auxiliary import AuxiliaryWindowPool
from lead.policy.transfuser.dataloader.stream_sampler import CachedClipSampler

STATE = (
    "cached_bev",
    "radar",
    "speed",
    "previous_target_point",
    "target_point",
    "next_target_point",
)
TARGETS = (
    "future_waypoints",
    "route",
    "target_speed",
    "brake",
    "scene_targets",
    "active_scenario_id",
)
CONTEXT = ("history_states", "history_actions", "history_mask", "scene_features")


def _map_route(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


_open_shard = lru_cache(maxsize=512)(_map_route)


class Replay(Dataset):
    def __init__(self, root, history=32, perturb=0.5, tasks=4, gap=4):
        self.root = Path(root)
        self.meta = json.loads((self.root / "manifest.json").read_text())
        if self.meta["format"] != "lead-rl-1" or history < 1 or not 0 <= perturb <= 1:
            raise ValueError("Unsupported RL cache or history")
        self.state_keys = tuple(
            k for k in STATE if not (k == "radar" and self.meta.get("vision_only"))
        )
        self.history = history
        self.perturb = perturb
        with np.load(self.root / "index.npz", allow_pickle=False) as f:
            self.names = f["names"].tolist()
            self.logs, self.times = f["logs"], f["times"]
        order = np.lexsort((self.times, self.logs))
        lengths = np.bincount(self.logs)
        self.local = np.empty_like(order)
        self.local[order] = np.arange(len(order)) - np.repeat(
            lengths.cumsum() - lengths, lengths
        )
        self.ids = np.flatnonzero(self.local + 1 < lengths[self.logs])
        if len(self.ids) != self.meta["transitions"]:
            raise ValueError("Incomplete transition index")
        self.pool = AuxiliaryWindowPool(self.logs, self.times, history, gap, tasks)

    def sampler(self, batch, world, rank, seed, workers):
        return CachedClipSampler(
            self,
            self.logs[self.ids],
            self.times[self.ids],
            batch_size=batch,
            world_size=world,
            rank=rank,
            seed=seed,
            workers=workers,
        )

    def __len__(self):
        return len(self.ids)

    def keep_mapped(self):
        # Route mmap objects hold descriptors and virtual addresses, not copies
        # of the dataset. Limit this cache per process on smaller systems.
        import resource

        limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        capacity = (
            len(self.names)
            if limit == resource.RLIM_INFINITY
            else min(len(self.names), max(1, (limit - 256) // 2))
        )
        self._reader = lru_cache(maxsize=capacity)(_map_route)

    def shard(self, log):
        reader = getattr(self, "_reader", _open_shard)
        return reader(self.root / "routes" / (self.names[log] + ".npy"))

    def window(self, x, v, t, extra=0):
        # A transition ending at j carries the control from j-1 to j.
        # Observed past controls are never replaced by unobserved future trajectories.
        out = {}
        for k in CONTEXT:
            states = int(k in ("history_states", "scene_features"))
            n = self.history + states + extra
            src = x[k][v, max(1 - states, t + 1 + extra - n) : t + 1 + extra]
            a = np.zeros((n, *src.shape[1:]), dtype=src.dtype)
            if len(src):
                a[-len(src) :] = src
            out[k] = torch.from_numpy(a)
        return out

    def auxiliary(self, indices):
        anchor = indices[-1]
        w = self.window(self.shard(int(self.logs[anchor])), 0, int(self.local[anchor]))
        if not w["history_mask"].all():
            return None
        return dict(
            aux_states=w["history_states"],
            aux_actions=w["history_actions"],
            aux_mask=w["history_mask"],
            aux_scene_features=w["scene_features"],
        )

    def __getitem__(self, idx):
        a = self.ids[idx]
        t = int(self.local[a])
        x = self.shard(int(self.logs[a]))
        v = int(np.random.rand() < self.perturb)
        row = self.window(x, v, t, 1)
        for k in getattr(self, "state_keys", STATE):
            row[k] = x[k][v, t : t + 2].copy()
        for k in TARGETS:
            row[k] = x[k][v, t].copy()
        row["next_future_waypoints"] = x["future_waypoints"][v, t + 1].copy()
        for k in ("reward", "terminated", "truncated"):
            row[k] = x[k][t]
        return row

    def collate(self, rows):
        batch = default_collate(rows)
        batch.update(
            self.pool.sample(
                tuple(int(i) for i in np.random.randint(0, 2**31, 4)), self.auxiliary
            )
        )
        return batch


def move(batch, device):
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    for k in ("scene_features", "aux_scene_features", "cached_bev"):
        out[k] = out[k].view(torch.bfloat16)
        if k != "cached_bev" or device.type == "cpu":
            out[k] = out[k].float()
    return out


def states(batch):
    current = {k: batch[k][:, 0] for k in STATE if k in batch}
    future = {k: batch[k][:, 1] for k in STATE if k in batch}
    for k in CONTEXT:
        current[k] = batch[k][:, :-1]
        future[k] = batch[k][:, 1:]
    current.update(
        {
            k: v
            for k, v in batch.items()
            if k.startswith("aux_") or k in ("scene_targets", "active_scenario_id")
        }
    )
    return current, future
