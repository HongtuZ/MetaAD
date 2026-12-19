"""Route-local GPU buffering for offline waypoint training."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from lead.policy.transfuser.dataloader.rl_replay import CONTEXT, STATE, TARGETS

LABELS = ("reward", "terminated", "truncated")
AUX = dict(
    aux_states="history_states",
    aux_actions="history_actions",
    aux_mask="history_mask",
    aux_scene_features="scene_features",
)
BF16 = ("cached_bev", "scene_features", "aux_scene_features")


@dataclass
class Plan:
    # Runs correspond to contiguous transitions, not states. Each needs one
    # extra end state, and a prefix for reconstructing the first history.
    runs: list
    indices: np.ndarray
    frames: int
    context: int


def make_plan(ds, ids):
    anchors = ds.ids[ids.ravel()]
    logs = ds.logs[anchors]
    ticks = ds.local[anchors]
    order = np.lexsort((ticks, logs))
    log, t = logs[order], ticks[order]
    cuts = np.flatnonzero((np.diff(log) != 0) | (np.diff(t) != 1)) + 1
    starts = np.r_[0, cuts]
    sizes = np.diff(np.r_[starts, len(order)])
    segments = np.repeat(np.arange(len(starts)), sizes)
    # Restore sampler order, including each rank's own randomized clip order.
    pos = np.arange(len(order))
    indices = np.empty((len(order), 2), dtype=np.int64)
    indices[order, 0] = pos + segments
    indices[order, 1] = pos + segments * (ds.history + 1)
    runs = list(
        zip(log[starts].tolist(), t[starts].tolist(), sizes.tolist(), strict=True)
    )
    return Plan(
        runs,
        indices.reshape(*ids.shape, 2),
        len(order) + len(starts),
        len(order) + len(starts) * (ds.history + 1),
    )


def plans(ds, ids, steps, max_runs):
    for lo in range(0, len(ids), steps):
        part = ids[lo : lo + steps]
        plan = make_plan(ds, part)
        if len(plan.runs) <= max_runs:
            yield plan
        else:
            if len(part) == 1:
                raise ValueError("Replay cannot hold one batch")
            yield from plans(ds, part, len(part) // 2, max_runs)


def dimensions(ds, batch, steps, runs):
    n = batch * steps
    example = ds.shard(0)
    h = ds.history
    tasks = 2 * ds.pool.tasks
    shape = {}
    for k in getattr(ds, "state_keys", STATE) + TARGETS + CONTEXT:
        length = n + (h + 1) * runs if k in CONTEXT else n + runs
        shape[k] = ((2, length, *example[k].shape[2:]), example[k].dtype)
    for k in LABELS:
        shape[k] = ((n + runs,), example[k].dtype)
    for k, v in AUX.items():
        length = h + int(v in ("history_states", "scene_features"))
        shape[k] = ((steps, tasks, length, *example[v].shape[2:]), example[v].dtype)
    shape["aux_task_id"] = ((steps, tasks), np.int64)
    shape["positions"] = ((steps, batch, 2), np.int64)
    shape["views"] = ((steps, batch), np.int64)
    return shape


def allocate(spec, device):
    return {
        k: torch.empty(
            shape,
            dtype=torch.from_numpy(np.empty((), dtype=dtype)).dtype,
            device=device,
            pin_memory=device.type == "cpu",
        )
        for k, (shape, dtype) in spec.items()
    }


def pack(ds, plan, arrays, rng, readers=None):
    steps, batch = plan.indices.shape[:2]
    arrays["positions"][:steps] = plan.indices
    # Draw per step so the same seed yields identical records even if one
    # rank selects smaller banks, or a fragmented sequence needs splitting.
    seeds = []
    for i in range(steps):
        arrays["views"][i] = rng.random(batch) < ds.perturb
        seeds.append(tuple(int(s) for s in rng.integers(2**31, size=4)))

    def fill_aux(i):
        aux = ds.pool.sample(seeds[i], ds.auxiliary)
        for k, v in aux.items():
            arrays[k][i] = v.numpy()

    pending = []
    if readers is not None:
        # Overlap cold route opens and disjoint auxiliary windows. Keep the
        # large copies sequential so RAM access stays contiguous.
        routes = dict.fromkeys(log for log, _, _ in plan.runs)
        opened = {log: readers.submit(ds.shard, log) for log in routes}
        pending.extend(readers.submit(fill_aux, i) for i in range(steps))

    f = c = 0
    h = ds.history
    for log, t, n in plan.runs:
        x = opened[log].result() if readers is not None else ds.shard(log)
        end = t + n + 1
        if end > len(x["timestamp_us"]):
            raise ValueError("Transition crosses a route boundary")
        for k in getattr(ds, "state_keys", STATE) + TARGETS:
            arrays[k][:, f : f + n + 1] = x[k][:, t:end]
        for k in LABELS:
            arrays[k][f : f + n] = x[k][t : t + n]
        # Zero-pad at route starts. Control j is the completed transition into
        # state j, so control zero is never a valid observation.
        for k in CONTEXT:
            source = max(t - h, int(k in ("history_actions", "history_mask")))
            pad = source - (t - h)
            if pad:
                arrays[k][:, c : c + pad] = 0
            arrays[k][:, c + pad : c + h + n + 1] = x[k][:, source:end]
        c += n + h + 1
        f += n + 1
    if readers is None:
        for i in range(steps):
            fill_aux(i)
    else:
        for result in pending:
            result.result()


def transfer(host, bank, plan):
    for k, v in host.items():
        if k in STATE + TARGETS + CONTEXT:
            # A slice across both views is strided and CUDA would allocate
            # another bank-sized contiguous temporary. Copy each view directly.
            n = plan.context if k in CONTEXT else plan.frames
            for view in range(2):
                bank[k][view, :n].copy_(v[view, :n], non_blocking=True)
        else:
            n = plan.frames if k in LABELS else len(plan.indices)
            bank[k][:n].copy_(v[:n], non_blocking=True)


def gather(bank, i, offsets):
    views = bank["views"][i]
    frames, context = bank["positions"][i].unbind(1)
    pair = frames[:, None] + offsets[:2]
    windows = context[:, None] + offsets
    batch = {}
    for k in STATE:
        if k not in bank:
            continue
        batch[k] = bank[k][views[:, None], pair]
    for k in TARGETS:
        batch[k] = bank[k][views, frames]
    # Every contiguous run includes its own right endpoint, even at bank boundaries.
    batch["next_future_waypoints"] = bank["future_waypoints"][views, frames + 1]
    for k in LABELS:
        batch[k] = bank[k][frames]
    for k in CONTEXT:
        ids = windows if k in ("history_states", "scene_features") else windows[:, 1:]
        batch[k] = bank[k][views[:, None], ids]
    for k in (*AUX, "aux_task_id"):
        batch[k] = bank[k][i]
    return batch


class GPUReplay:
    """One pinned staging area, a ring of device banks and a dedicated copy stream."""

    def __init__(
        self,
        ds,
        sampler,
        batch,
        device,
        seed,
        rank,
        steps=0,
        limit=0,
        workers=4,
        depth=2,
    ):
        self.ds = ds
        self.sampler = sampler
        self.batch = batch
        self.device = device
        self.workers = workers
        self.seed = seed
        self.rank = rank
        self.limit = min(limit or len(sampler) // batch, len(sampler) // batch)
        if self.limit < 1 or steps < 0 or depth < 0 or depth == 1:
            raise ValueError("Invalid replay size")
        # Recheck free memory on shared GPUs while allocating, before pinning RAM.
        count = min(self.limit, steps or max(1, 32768 // batch))
        while True:
            free, _ = torch.cuda.mem_get_info(device)
            reserve = max(8 * 2**30, 32 * 2**20 * batch)
            if not depth:
                reserve = max(
                    6 * 2**30, 24 * 2**20 * batch, min(12 * 2**30, int(free * 0.60))
                )
            budget = free - reserve
            if not depth:
                budget = min(budget, int(free * 0.75))
            runs = min(count * batch, 2 * batch + (count * batch + 15) // 16)
            spec = dimensions(ds, batch, count, runs)
            size = sum(
                int(np.prod(shape)) * np.dtype(dtype).itemsize
                for shape, dtype in spec.values()
            )
            count_needed = max(2, (self.limit + count - 1) // count)
            target = min(depth or 5, budget // size, count_needed)
            banks = []
            if target >= 2:
                for _ in range(target):
                    if torch.cuda.mem_get_info(device)[0] < reserve + size:
                        break
                    try:
                        banks.append(allocate(spec, device))
                    except torch.cuda.OutOfMemoryError:
                        break
                if len(banks) >= 2 and torch.cuda.mem_get_info(device)[0] >= reserve:
                    break
                banks.clear()
                torch.cuda.empty_cache()
            if count == 1 or (steps and depth):
                raise ValueError(
                    "Not enough GPU memory for replay. Reduce --replay-batches or --batch."
                )
            count = max(1, count // 2)
        self.banks = banks
        self.depth = len(banks)
        self.steps = count
        self.max_runs = runs
        self.bytes = self.depth * size
        self.wait = 0.0
        self.blocks = 0
        print(  # noqa: T201
            f"[replay rank={rank}] {self.depth} banks, {count} batches/bank, {self.bytes / 2**30:.2f} GiB GPU, {size / 2**30:.2f} GiB pinned",
            flush=True,
        )
        self.host = allocate(spec, torch.device("cpu"))
        self.arrays = {k: v.numpy() for k, v in self.host.items()}
        # Reinterpret BF16 bit patterns before indexing (uint16 has no CUDA gather).
        self.buffers = [
            {k: (v.view(torch.bfloat16) if k in BF16 else v) for k, v in bank.items()}
            for bank in self.banks
        ]
        self.offsets = torch.arange(ds.history + 2, device=device)
        self.stream = torch.cuda.Stream(device=device)
        ds.keep_mapped()

    def __len__(self):
        return self.limit

    def _fill(self, slot, plan, rng, previous_copy, consumed, readers):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            # The DMA engine must finish reading pinned pages before CPU reuse.
            if previous_copy is not None:
                previous_copy.synchronize()
            cache = getattr(self.ds, "_reader", None)
            cold = cache is None or cache.cache_info().currsize < 0.85 * len(
                self.ds.names
            )
            pack(
                self.ds,
                plan,
                self.arrays,
                rng,
                readers if self.workers and cold else None,
            )
            if consumed is not None:
                self.stream.wait_event(consumed)
            transfer(self.host, self.banks[slot], plan)
            return self.stream.record_event()

    def __iter__(self):
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        rng = np.random.default_rng((self.seed, self.sampler.epoch, self.rank))
        ids = np.fromiter(
            self.sampler, dtype=np.int64, count=len(self.sampler)
        ).reshape(-1, self.batch)
        self.epoch_ids = ids[: self.limit]
        chunks = plans(self.ds, self.epoch_ids, self.steps, self.max_runs)
        # A single producer serializes writes to the pinned pages and RNG.
        # Enqueue a replacement only after the consumer has released that slot.
        with (
            ThreadPoolExecutor(
                max_workers=max(1, self.workers), thread_name_prefix="route"
            ) as readers,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay") as pool,
        ):
            queue = deque()
            previous = None

            def fill(slot, part, consumed):
                nonlocal previous
                previous = self._fill(slot, part, rng, previous, consumed, readers)
                return previous

            def enqueue(slot, consumed):
                part = next(chunks, None)
                if part is not None:
                    queue.append(
                        (
                            slot,
                            len(part.indices),
                            pool.submit(fill, slot, part, consumed),
                        )
                    )

            for slot in range(self.depth):
                enqueue(slot, None)
            while queue:
                slot, steps, pending = queue.popleft()
                started = perf_counter()
                ready = pending.result()
                self.wait += perf_counter() - started
                self.blocks += 1
                current.wait_event(ready)
                for i in range(steps):
                    self.current_views = self.buffers[slot]["views"][i]
                    yield gather(self.buffers[slot], i, self.offsets)
                enqueue(slot, current.record_event())
