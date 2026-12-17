"""Independent, rank-local positive pairs from the training split."""

import logging
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np
from torch.utils.data import DistributedSampler, default_collate

from lead.policy.transfuser.dataloader.stream_sampler import StreamIndex

LOG = logging.getLogger(__name__)


class MetaIndex(NamedTuple):
    anchor: int | StreamIndex
    seed: tuple[int, int, int, int]


class MetaTrainingSampler(DistributedSampler[MetaIndex]):
    """Send epoch and logical batch number to workers, independent of prefetch."""

    def __init__(self, anchors: DistributedSampler, batch_size: int) -> None:
        super().__init__(
            anchors.dataset,
            num_replicas=anchors.num_replicas,
            rank=anchors.rank,
            seed=anchors.seed,
            drop_last=anchors.drop_last,
        )
        self.anchors = anchors
        self.batch_size = batch_size

    def __len__(self) -> int:
        return len(self.anchors)

    def __iter__(self) -> Iterator[MetaIndex]:
        self.anchors.set_epoch(self.epoch)
        for pos, anchor in enumerate(self.anchors):
            yield MetaIndex(
                anchor, (self.seed, self.epoch, self.rank, pos // self.batch_size)
            )


class AuxiliaryWindowPool:
    """Index K+1 consecutive 4 Hz states, never crossing log or time gaps."""

    def __init__(
        self, logs: np.ndarray, times: np.ndarray, length: int, gap: int, tasks: int
    ):
        if tasks < 2 or gap < 1 or length < 1:
            raise ValueError(
                "Meta needs >=2 tasks, a positive window length and >=1 gap step"
            )
        self.length = length
        self.tasks = tasks
        self.order = np.lexsort((times, logs))
        names, stamps = logs[self.order], times[self.order]
        if len(stamps):
            # Multiple views or repeated copies of an anchor are one state.
            keep = np.r_[True, (names[1:] != names[:-1]) | (stamps[1:] != stamps[:-1])]
            self.order, names, stamps = self.order[keep], names[keep], stamps[keep]
        self.groups: list[tuple[np.ndarray, np.ndarray]] = []
        cuts = np.flatnonzero(names[1:] != names[:-1]) + 1
        interval = 250_000
        for lo, hi in zip([0, *cuts], [*cuts, len(stamps)], strict=True):
            if hi - lo < 2 * length + gap + 1:
                continue
            # Compare run IDs instead of materializing all sliding windows.
            runs = np.cumsum(np.diff(stamps[lo:hi], prepend=stamps[lo]) != interval)
            ends = lo + length + np.flatnonzero(runs[length:] == runs[:-length])
            if len(ends) < 2:
                continue
            end_times = stamps[ends]
            second = np.searchsorted(end_times, end_times + (length + gap) * interval)
            if second[0] < len(ends):
                self.groups.append((ends, second[second < len(ends)]))
        LOG.info(
            "Meta auxiliary pool: %d/%d logs eligible, %d rejected",
            len(self.groups),
            len(cuts) + int(bool(len(stamps))),
            len(cuts) + int(bool(len(stamps))) - len(self.groups),
        )
        if len(self.groups) < tasks:
            raise ValueError(
                f"Need {tasks} distinct training logs with separated complete windows; found {len(self.groups)}. Reduce meta_aux_tasks (minimum 2) or gap."
            )

    def pair(
        self, group: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        ends, second = self.groups[group]
        i = rng.integers(len(second))
        j = rng.integers(second[i], len(ends))
        a, b = ends[i], ends[j]
        return self.order[a - self.length : a + 1], self.order[b - self.length : b + 1]

    def sample(
        self, seed: tuple[int, int, int, int], read: Callable[[np.ndarray], dict | None]
    ) -> dict:
        rng = np.random.default_rng(seed)
        clips = []
        # A complete anchor index can still have missing raw ticks or controls.
        # Reject that pair and try a different log, never duplicate a negative.
        for group in rng.permutation(len(self.groups)):
            first, second = self.pair(int(group), rng)
            a = read(first)
            if a is None:
                continue
            b = read(second)
            if b is None:
                continue
            task = len(clips) // 2
            clips.extend((dict(a, aux_task_id=task), dict(b, aux_task_id=task)))
            if len(clips) == 2 * self.tasks:
                return default_collate(clips)
        raise RuntimeError(
            f"Found only {len(clips) // 2} valid auxiliary pairs for {self.tasks} tasks"
        )
