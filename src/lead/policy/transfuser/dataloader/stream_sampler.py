"""Sample independent driving streams across the rows of successive batches."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from torch.utils.data import DistributedSampler

from lead.api.abstract_dataset import SizedDataset


class StreamIndex(NamedTuple):
    scene_id: int
    perturb: bool
    continues: bool


class DrivingStreamSampler(DistributedSampler[StreamIndex]):
    """Shuffle short clips, then walk one clip per batch row on each rank.

    All ranks construct the same permutation and consume disjoint rows. A
    continuation is valid only at the next camera tick in the same log.
    """

    def __init__(
        self,
        dataset: SizedDataset,
        log_ids: np.ndarray,
        timestamps: np.ndarray,
        *,
        interval_us: int,
        perturb_probability: float,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
    ) -> None:
        super().__init__(
            dataset, num_replicas=world_size, rank=rank, seed=seed, drop_last=True
        )
        self.batch_size = batch_size
        self.num_samples = self.num_samples // batch_size * batch_size
        self.total_size = self.num_samples * world_size
        self.log_ids = log_ids
        self.timestamps = timestamps
        self.interval_us = interval_us
        self.perturb_probability = perturb_probability
        self.order = np.lexsort((timestamps, log_ids))

    def __iter__(self) -> Iterator[StreamIndex]:
        if not self.total_size:
            return
        rows = _clip_rows(
            self.order,
            self.total_size,
            self.num_replicas,
            self.batch_size,
            self.rank,
            self.seed + self.epoch,
        )
        rng = np.random.default_rng([self.seed, self.epoch, self.rank])
        perturb = np.zeros(self.batch_size, dtype=bool)
        for step, current in enumerate(rows.T):
            if step == 0:
                continues = np.zeros(self.batch_size, dtype=bool)
            else:
                previous = rows[:, step - 1]
                delta = self.timestamps[current] - self.timestamps[previous]
                continues = (self.log_ids[current] == self.log_ids[previous]) & (
                    delta == self.interval_us
                )
            perturb[~continues] = (
                rng.random(np.count_nonzero(~continues)) < self.perturb_probability
            )
            for index, view, keep in zip(current, perturb, continues, strict=True):
                yield StreamIndex(int(index), bool(view), bool(keep))


def _clip_rows(order, total_size, num_replicas, batch_size, rank, seed):
    rng = np.random.default_rng(seed)
    # Shift clip boundaries each epoch. Keep the short final clip too.
    order = np.roll(order, rng.integers(len(order)))
    clip_size = 64
    chunks = np.arange(0, len(order), clip_size)
    rng.shuffle(chunks)
    positions = (chunks[:, None] + np.arange(clip_size)).ravel()
    order = order[positions[positions < len(order)][:total_size]]
    rows = order.reshape(num_replicas * batch_size, -1)[rank::num_replicas]
    # Stagger clip boundaries across rows to avoid simultaneous cold starts.
    for row in rows:
        row[:] = np.roll(row, rng.integers(len(row)))
    return rows


class CachedClipSampler(DistributedSampler[int]):
    """Assign each worker stable rows of shuffled clips without carrying model state.

    DataLoader hands out whole batches in round-robin order. Interleave worker
    slices so a worker sees the next frame in its own rows on its next turn.
    Keep every full global batch even when the step count is not a multiple
    of the worker count. Views and auxiliary anchor pairs remain independent.
    """

    def __init__(
        self,
        dataset,
        log_ids,
        timestamps,
        *,
        batch_size,
        world_size,
        rank,
        seed,
        workers,
    ):
        super().__init__(
            dataset, num_replicas=world_size, rank=rank, seed=seed, drop_last=True
        )
        self.batch_size = batch_size
        self.num_samples = self.num_samples // batch_size * batch_size
        self.total_size = self.num_samples * world_size
        self.order = np.lexsort((timestamps, log_ids))
        self.workers = max(1, workers)

    def __iter__(self) -> Iterator[int]:
        if not self.total_size:
            return
        rows = _clip_rows(
            self.order,
            self.total_size,
            self.num_replicas,
            self.batch_size,
            self.rank,
            self.seed + self.epoch,
        )
        steps = rows.shape[1]
        counts = np.full(self.workers, steps // self.workers)
        counts[: steps % self.workers] += 1
        starts = np.cumsum(counts) - counts
        positions = np.arange(steps)
        columns = starts[positions % self.workers] + positions // self.workers
        yield from rows[:, columns].T.ravel().tolist()
