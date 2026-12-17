"""Full-cache round trips and DDP/DataLoader locality."""

import numpy as np
import pytest
import torch

from lead.cache.cache_store import CacheStoreWriter, encode_tensor, write_manifest
from lead.config import load_lead_config
from lead.policy.transfuser.dataloader.cached_dataset import CachedPosttrainDataset
from lead.policy.transfuser.dataloader.dataset import TransfuserDataset
from lead.policy.transfuser.dataloader.frozen_bev import VIEWS
from lead.policy.transfuser.dataloader.posttrain_cache import (
    fingerprint,
    index_digest,
    pack_features,
)
from lead.policy.transfuser.dataloader.stream_sampler import CachedClipSampler


@pytest.mark.parametrize("workers", [0, 1, 3, 8, 128])
def test_disjoint_reproducible_clips(workers):
    logs = np.repeat(np.arange(61), 131)
    times = np.tile(np.arange(131) * 250000, 61)
    data = range(len(logs))

    def batches(rank, epoch):
        s = CachedClipSampler(
            data,
            logs,
            times,
            batch_size=16,
            world_size=4,
            rank=rank,
            seed=42,
            workers=workers,
        )
        s.set_epoch(epoch)
        return np.array(list(s)).reshape(-1, 16)

    all_ranks = np.stack([batches(i, 2) for i in range(4)])
    assert np.unique(all_ranks).size == all_ranks.size == len(data) // 64 * 64
    np.testing.assert_array_equal(all_ranks[0], batches(0, 2))
    assert not np.array_equal(all_ranks[0], batches(0, 3))
    if workers == 8:
        prev, cur = all_ranks[:, :-workers], all_ranks[:, workers:]
        assert (
            np.mean((logs[cur] == logs[prev]) & (times[cur] - times[prev] == 250000))
            > 0.94
        )


def test_cache_only_training_and_aux(tmp_path):
    cfg = load_lead_config()
    c = cfg.policy.transfuser
    c.apply_overrides(
        dict(
            posttrain_cache=str(tmp_path),
            use_meta_planning_decoder=True,
            use_planning_decoder=True,
            freeze_backbone=True,
            use_depth=False,
            use_semantic=False,
            meta_use_scene_context=True,
            meta_stream_training=True,
            meta_history_length=16,
        )
    )
    cfg.training.experiment.visualize_training = False
    cfg.training.data.apply_overrides(
        dict(
            use_color_augmentation=False,
            use_sensor_perturbation=True,
            sensor_perturbation_probability=1.0,
        )
    )
    names = np.array(["log"])
    logs = np.array([0, 0])
    times = np.array([100, 250100])
    np.savez(tmp_path / "index.npz", names=names, logs=logs, times=times)
    with pytest.raises(FileNotFoundError):
        CachedPosttrainDataset(cfg, "test")
    dummy = object.__new__(TransfuserDataset)
    dummy.lead_config = cfg
    fp = fingerprint(cfg, dummy.cache_finger_print, "test")
    fp["index_sha256"] = index_digest(names, logs, times)
    writer = CacheStoreWriter(tmp_path)
    pooled = torch.randn(17, 2048).bfloat16().float()
    for view_idx, view in enumerate(VIEWS):
        row = dict(
            history_states=np.ones((17, c.meta_ego_state_dim), np.float32),
            history_actions=np.zeros((16, 3), np.float32),
            history_mask=np.ones(16, dtype=bool),
            cached_bev=torch.full((512, 10, 12), view_idx, dtype=torch.bfloat16),
            scene_features=pooled,
            route=np.zeros((10, 2)),
            future_waypoints=np.zeros((8, 2)),
        )
        pack_features(row)
        for k, v in row.items():
            writer.write(view, "log", "100", k, encode_tensor(v, "raw"))
    writer.close()
    write_manifest(
        tmp_path,
        dict(
            views=list(VIEWS), tensors=dict.fromkeys(row, "raw"), cache_finger_print=fp
        ),
    )
    with pytest.raises(ValueError, match="backbone_sha256"):
        CachedPosttrainDataset(cfg, "wrong")
    ds = CachedPosttrainDataset(cfg, "test")
    assert ds[0].extras["cached_bev"].eq(1).all()
    assert ds.read_sample(0, VIEWS[0]).extras["cached_bev"].eq(0).all()
    aux = ds._read_aux_window(np.array([0]))
    torch.testing.assert_close(aux["aux_scene_features"], pooled, rtol=0, atol=0)
    assert set(aux) == {"aux_states", "aux_actions", "aux_mask", "aux_scene_features"}
    with pytest.raises(KeyError, match="Missing posttrain sample"):
        ds[1]
    ds._cache_reader.close()
    c.max_speed_mps = 30.0
    with pytest.raises(ValueError, match="history_scales"):
        CachedPosttrainDataset(cfg, "test")
    c.max_speed_mps = 25.0
    c.meta_history_length = 8
    with pytest.raises(ValueError, match="driving_history_length"):
        CachedPosttrainDataset(cfg, "test")


def test_worker_mapping_limit(tmp_path):
    from lead.cache.cache_store import CacheStoreReader

    writer = CacheStoreWriter(tmp_path)
    for i in range(3):
        writer.write(VIEWS[0], str(i), "0", "value", encode_tensor(i, "raw"))
    writer.close()
    write_manifest(
        tmp_path,
        dict(views=[VIEWS[0]], tensors={"value": "raw"}, cache_finger_print={}),
    )
    with pytest.raises(ValueError, match="positive"):
        CacheStoreReader(tmp_path, {}, max_open_logs=0)
    reader = CacheStoreReader(tmp_path, {}, max_open_logs=2)
    for i in [0, 1, 0, 2, 1, 0]:
        assert reader.read(VIEWS[0], str(i), "0", ["value"]) == {"value": i}
        assert len(reader._envs) <= 2
    reader.close()
