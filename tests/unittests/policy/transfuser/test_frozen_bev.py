"""Frozen feature shards and training-time bypass checks."""

import pytest
import torch

from lead.policy.transfuser.dataloader.frozen_bev import (
    VIEWS,
    FrozenBEVStore,
    atomic_save,
    backbone_digest,
    shard_path,
)


def test_view_gap_checkpoint_and_missing_anchor(tmp_path):
    model = torch.nn.BatchNorm1d(3)
    digest = backbone_digest(model)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        FrozenBEVStore(tmp_path, {})
    atomic_save(
        tmp_path / "manifest.json",
        {"signature": {"format": 1}, "backbone_sha256": digest},
    )
    for view_idx, view in enumerate(VIEWS):
        path = shard_path(tmp_path, "recording", view)
        path.parent.mkdir()
        atomic_save(
            path,
            dict(
                view=view,
                log="recording",
                backbone_sha256=digest,
                times=torch.tensor([0, 250000, 750000, 1000000]),
                bev=torch.full((4, 2, 2, 2), float(view_idx), dtype=torch.bfloat16),
                pooled=torch.arange(4).reshape(4, 1).bfloat16() + view_idx * 10,
            ),
        )
    store = FrozenBEVStore(tmp_path, {"format": 1})
    store.verify(model)
    model.running_mean.add_(1)
    with pytest.raises(ValueError, match="checkpoint"):
        store.verify(model)
    with pytest.raises(ValueError, match="configuration"):
        FrozenBEVStore(tmp_path, {"format": 2})
    for i, view in enumerate(VIEWS):
        row = store.lookup("recording", view, 1000000, 3)
        assert row["valid_steps"] == 1
        assert row["cached_bev"].eq(i).all()
        assert row["scene_features"].flatten().tolist() == [
            0,
            0,
            2 + 10 * i,
            3 + 10 * i,
        ]
        first = store.lookup("recording", view, 0, 3, pooled_only=True)
        assert first["valid_steps"] == 0 and "cached_bev" not in first
        with pytest.raises(KeyError, match="Missing"):
            store.lookup("recording", view, 500000, 3)
