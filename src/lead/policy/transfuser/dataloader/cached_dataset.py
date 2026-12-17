"""Strict cache-only input for frozen MetaPlanning, including auxiliary windows."""

import time
from pathlib import Path

import numpy as np
from torch.utils.data import DistributedSampler

from lead.cache.cache_store import CacheStoreReader, SampleCacheAddress, read_manifest
from lead.policy.transfuser.dataloader.auxiliary import (
    AuxiliaryWindowPool,
    MetaIndex,
    MetaTrainingSampler,
)
from lead.policy.transfuser.dataloader.dataset import TransfuserDataset
from lead.policy.transfuser.dataloader.frozen_bev import VIEWS
from lead.policy.transfuser.dataloader.posttrain_cache import (
    CONTEXT,
    fingerprint,
    index_digest,
    unpack_features,
)
from lead.policy.transfuser.dataloader.stream_sampler import CachedClipSampler


class CachedPosttrainDataset(TransfuserDataset):
    """No SceneLoader, source LMDB or .pt lookup, including during epoch-end plots."""

    def __init__(self, lead_config, backbone_sha256):
        self.lead_config = lead_config
        self.policy_config = c = lead_config.policy.transfuser
        data = lead_config.training.data
        if (
            not c.freeze_backbone
            or c.use_depth
            or c.use_semantic
            or not c.meta_use_scene_context
            or not c.use_meta_planning_decoder
            or data.use_color_augmentation
            or lead_config.training.experiment.visualize_training
        ):
            raise ValueError(
                "Posttrain cache requires a frozen MetaPlanning run without RGB heads or augmentation"
            )
        root = Path(c.posttrain_cache)
        with np.load(root / "index.npz", allow_pickle=False) as index:
            self.names = index["names"].tolist()
            self.logs, self.times = index["logs"], index["times"]
            digest = index_digest(index["names"], self.logs, self.times)
        fp = fingerprint(lead_config, self.cache_finger_print, backbone_sha256)
        # The cache stores overlapping 4 Hz windows. Validate its own horizon
        # and all other fingerprint fields before reading older chunks.
        manifest = read_manifest(root)
        stored = manifest["cache_finger_print"] if manifest else {}
        self._stored_steps = int(stored.get("driving_history_length", 0))
        self._history_steps = c.driving_history_length
        if 0 < self._stored_steps < self._history_steps:
            fp["driving_history_length"] = str(self._stored_steps)
            fp["meta_history_ticks"] = str(self._stored_steps * c.meta_camera_stride)
        self._cache_reader = CacheStoreReader(
            root, fp | {"index_sha256": digest}, max_open_logs=512
        )
        self.fields = tuple(sorted(self._cache_reader.tensor_names))
        if not all(self._cache_reader.has_sensor_view(v) for v in VIEWS) or not set(
            CONTEXT + ("cached_bev", "route", "future_waypoints")
        ) <= set(self.fields):
            raise ValueError("Incomplete dual-view MetaPlanning cache")
        self._aux_pool = None
        self.frozen_store = None
        self.perturb_probability = (
            data.sensor_perturbation_probability
            if data.use_sensor_perturbation
            else 0.0
        )

    def __len__(self):
        return len(self.logs)

    def sample_log_name(self, scene_index):
        return self.names[self.logs[scene_index]]

    def sample_cache_address(self, scene_index):
        return SampleCacheAddress(
            self.sample_log_name(scene_index), str(self.times[scene_index])
        )

    def sample_sensor_views(self, scene_index):
        return list(VIEWS)

    def with_sensor_history_replay(self):
        return self

    def _row(self, i, view, fields):
        log, stamp = self.sample_cache_address(i)
        row = self._cache_reader.read(view, log, stamp, fields)
        if row is None:
            raise KeyError(f"Missing posttrain sample {view}/{log}/{stamp}")
        if self._history_steps > self._stored_steps:
            self._extend_history(row, view, log, int(stamp))
        return unpack_features(row)

    def _extend_history(self, row, view, log, stamp):
        """Join adjacent windows at the common state before unpacking BF16."""
        length, stored = self._history_steps, self._stored_steps
        if stored <= 0:
            raise ValueError("Missing cached history length")
        result = {}
        for key in CONTEXT:
            value = row[key]
            states = key in ("history_states", "scene_features")
            if len(value) != stored + int(states):
                raise ValueError(f"Unexpected cached length for {key}")
            result[key] = np.zeros(
                (length + int(states), *value.shape[1:]), value.dtype
            )
            if states:
                result[key][-1] = value[-1]

        chunk = row
        end = length
        while end:
            take = min(end, stored)
            # The newer chunk already supplied the common state. A missing
            # transition ends the usable suffix, including at a log boundary.
            mask = chunk["history_mask"][-take:]
            if not mask.all():
                take = int(np.argmax(~mask[::-1]))
            for key in CONTEXT:
                result[key][end - take : end] = chunk[key][stored - take : stored]
            end -= take
            if not end or take < stored:
                break
            stamp -= stored * 250_000
            chunk = self._cache_reader.read(view, log, str(stamp), CONTEXT)
            if chunk is None:
                raise KeyError(f"Missing posttrain history {view}/{log}/{stamp}")
        row.update(result)

    def read_sample(self, scene_index, sensor_view):
        start = time.perf_counter()
        row = self._row(scene_index, sensor_view, self.fields)
        row["loading_time"] = time.perf_counter() - start
        return self.sample_class.from_outputs(row)

    def __getitem__(self, scene_index):
        i = scene_index.anchor if isinstance(scene_index, MetaIndex) else scene_index
        sample = self.read_sample(
            int(i), VIEWS[int(np.random.rand() < self.perturb_probability)]
        )
        if isinstance(scene_index, MetaIndex):
            sample.extras["_meta_seed"] = scene_index.seed
        return sample

    def _read_aux_window(self, indices):
        row = self._row(int(indices[-1]), VIEWS[0], CONTEXT)
        if not row["history_mask"].all():
            return None
        return dict(
            aux_states=row["history_states"],
            aux_actions=row["history_actions"],
            aux_mask=row["history_mask"],
            aux_scene_features=row["scene_features"],
        )

    def training_sampler(self, batch_size, world_size, rank):
        c = self.policy_config
        t = self.lead_config.training
        self._aux_pool = AuxiliaryWindowPool(
            self.logs,
            self.times,
            c.driving_history_length,
            c.meta_aux_gap_steps,
            c.meta_aux_tasks,
        )
        if c.meta_stream_training:
            if not t.data.loader_in_order:
                raise ValueError("Cached clip sampling requires ordered batches")
            workers = t.num_assigned_cpu_cores * t.data.workers_per_cpu_core
            anchors = CachedClipSampler(
                self,
                self.logs,
                self.times,
                batch_size=batch_size,
                world_size=world_size,
                rank=rank,
                seed=t.experiment.seed,
                workers=workers,
            )
        else:
            anchors = DistributedSampler(
                self, num_replicas=world_size, rank=rank, seed=t.experiment.seed
            )
        return MetaTrainingSampler(anchors, batch_size)
