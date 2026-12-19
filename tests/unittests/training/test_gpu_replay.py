"""Exact replay comparisons with the original sample-by-sample loader."""

import copy
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from lead.policy.transfuser.dataloader.auxiliary import AuxiliaryWindowPool
from lead.policy.transfuser.dataloader.gpu_replay import (
    BF16,
    GPUReplay,
    dimensions,
    gather,
    make_plan,
    pack,
    plans,
)
from lead.policy.transfuser.dataloader.rl_replay import STATE, TARGETS, Replay, move


def small():
    ds = Replay.__new__(Replay)
    length = 21
    ds.history = 4
    ds.perturb = 0.5
    ds.logs = np.repeat(np.arange(4), length)
    ds.times = np.tile(np.arange(length) * 250_000, 4)
    ds.local = ds.times // 250_000
    ds.ids = np.flatnonzero(ds.local + 1 < length)
    ds.pool = AuxiliaryWindowPool(ds.logs, ds.times, ds.history, 1, 2)
    rng = np.random.default_rng(7)
    shards = []
    for _ in range(4):
        x = {k: rng.random((2, length, 3), dtype=np.float32) for k in STATE + TARGETS}
        x.update(
            history_states=rng.random((2, length, 7), dtype=np.float32),
            history_actions=rng.random((2, length, 3), dtype=np.float32),
            history_mask=np.tile(np.arange(length) > 0, (2, 1)),
            timestamp_us=np.arange(length) * 250_000,
            reward=rng.random(length - 1, dtype=np.float32),
            terminated=np.zeros(length - 1, bool),
            truncated=np.arange(length - 1) == length - 2,
        )
        for k in ("scene_features", "cached_bev"):
            x[k] = rng.integers(0, 16000, size=(2, length, 8), dtype=np.uint16)
        shards.append(x)
    ds.shard = shards.__getitem__
    ds.keep_mapped = lambda: None
    return ds


def reference(ds, ids, rng):
    # View selection in this reference must not change the concurrent GPU producer.
    ds = copy.copy(ds)
    p = ds.perturb
    for row in ids:
        v = rng.random(len(row)) < ds.perturb
        items = []
        for idx, view in zip(row, v, strict=True):
            ds.perturb = float(view)
            items.append(ds[idx])
        ds.perturb = p
        result = default_collate(items)
        result.update(
            ds.pool.sample(
                tuple(int(s) for s in rng.integers(2**31, size=4)), ds.auxiliary
            )
        )
        yield result


def assert_equal(got, expected):
    assert got.keys() == expected.keys()
    for key, v in expected.items():
        if key in BF16:
            v = v.view(torch.bfloat16)
            if key != "cached_bev":
                v = v.float()
        torch.testing.assert_close(got[key].cpu(), v, rtol=0, atol=0, msg=key)


def test_disordered_runs_and_route_boundaries():
    ds = small()
    ids = np.array([[1, 20, 19, 18], [41, 0, 21, 79], [2, 40, 60, 22]])
    plan = make_plan(ds, ids)
    assert plan.frames == ids.size + len(plan.runs)
    assert plan.frames < 2 * ids.size
    spec = dimensions(ds, ids.shape[1], len(ids), len(plan.runs))
    arrays = {k: np.empty(shape, dtype=dtype) for k, (shape, dtype) in spec.items()}
    pack(ds, plan, arrays, np.random.default_rng(123))
    bank = {k: torch.from_numpy(v) for k, v in arrays.items()}
    for k in BF16:
        bank[k] = bank[k].view(torch.bfloat16)
    for i, expected in enumerate(reference(ds, ids, np.random.default_rng(123))):
        got = gather(bank, i, torch.arange(ds.history + 2))
        for k in ("scene_features", "aux_scene_features"):
            got[k] = got[k].float()
        assert_equal(got, expected)


def test_bounded_plans():
    ds = small()
    ids = np.arange(0, 60, 2).reshape(10, 3)
    chunks = list(plans(ds, ids, 8, 6))
    assert sum(len(p.indices) for p in chunks) == len(ids)
    assert all(len(p.runs) <= 6 for p in chunks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("depth", [0, 2, 3, 5])
def test_async_reuse_and_tail(depth):
    ds = small()
    sampler = ds.sampler(3, 1, 0, 7, 1)
    device = torch.device("cuda", 0)
    replay = GPUReplay(ds, sampler, 3, device, 42, 0, steps=2, limit=11, depth=depth)
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        ids = np.asarray(list(sampler)).reshape(-1, 3)[:11]
        rng = np.random.default_rng((42, epoch, 0))
        expected = [
            b for i in range(0, len(ids), 2) for b in reference(ds, ids[i : i + 2], rng)
        ]
        for b, ref in zip(replay, expected, strict=True):
            assert_equal(move(b, device), ref)


@pytest.mark.skipif(
    "RL_TEST_ROOT" not in os.environ or not torch.cuda.is_available(),
    reason="Real RL cache and CUDA required",
)
def test_real_cache_parity():
    ds = Replay(Path(os.environ["RL_TEST_ROOT"]))
    sampler = ds.sampler(32, 4, 0, 42, 1)
    device = torch.device("cuda", 0)
    replay = GPUReplay(ds, sampler, 32, device, 42, 0, steps=4, limit=13, depth=3)
    sampler.set_epoch(8)
    ids = np.asarray(list(sampler)).reshape(-1, 32)[:13]
    rng = np.random.default_rng((42, 8, 0))
    expected = (
        b for i in range(0, len(ids), 4) for b in reference(ds, ids[i : i + 4], rng)
    )
    for b, ref in zip(replay, expected, strict=True):
        assert_equal(move(b, device), ref)


def test_auto_replay_allocation_race(monkeypatch):
    """A competing job consumes memory after the first bank is allocated."""
    from lead.policy.transfuser.dataloader import gpu_replay

    ds = small()
    sampler = ds.sampler(3, 1, 0, 7, 1)
    calls = []

    def race(spec, device):
        calls.append(spec["positions"][0][0])
        if len(calls) == 2:
            raise torch.cuda.OutOfMemoryError("competing allocation")
        return {
            k: torch.from_numpy(np.empty(shape, dtype=dtype))
            for k, (shape, dtype) in spec.items()
        }

    monkeypatch.setattr(gpu_replay, "allocate", race)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (40 * 2**30, 80 * 2**30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: None)
    replay = GPUReplay(ds, sampler, 3, torch.device("cpu"), 42, 0, steps=12, limit=12, depth=0)
    assert calls == [12, 12, 6, 6, 6]
    assert replay.steps == 6 and replay.depth == 2
    assert len(replay) == 12
