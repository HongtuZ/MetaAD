"""Extract both action views from the policy's actual supervised targets."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import yaml

from lead.cache.codec import decode_tensor
from lead.cache.lmdb_backend import open_log_read_env

VIEWS = ("normal_view", "perturbated_view")
TIMES = None
ROOT = None


def cache_id(root):
    digest = hashlib.sha256()
    for name in ("index.npz", "manifest.yaml"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def load_index(root):
    with np.load(root / "index.npz", allow_pickle=False) as idx:
        names, logs, times = (idx[k] for k in ("names", "logs", "times"))
    if (
        len(logs) != len(times)
        or not len(logs)
        or len(set(names)) != len(names)
        or logs.min() != 0
        or logs.max() != len(names) - 1
        or len(np.unique(logs)) != len(names)
    ):
        raise ValueError("Invalid anchor index")
    order = np.lexsort((times, logs))
    groups = np.split(order, np.flatnonzero(np.diff(logs[order])) + 1)
    if any(len(g) < 2 or not (np.diff(times[g]) == 250_000).all() for g in groups):
        raise ValueError("Expected at least two contiguous 4 Hz anchors per route")
    return names, groups, times


def read_actions(job):
    name, ids = job
    result = np.empty((len(ids), 2, 8, 2), dtype=np.float32)
    keys = [f"{t}/future_waypoints".encode() for t in TIMES[ids]]
    for j, view in enumerate(VIEWS):
        with open_log_read_env(ROOT / view / name) as env, env.begin() as txn:
            for i, key in enumerate(keys):
                value = txn.get(key)
                if value is None:
                    raise KeyError((view, name, key))
                wp = decode_tensor(value)
                if wp.shape != (8, 2):
                    raise ValueError((view, name, key, wp.shape))
                result[i, j] = wp
    if not np.isfinite(result).all():
        raise ValueError(name)
    return ids, result


def main():
    global ROOT, TIMES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    ROOT = args.cache.resolve()
    manifest = yaml.safe_load((ROOT / "manifest.yaml").read_text())
    if manifest["cache_finger_print"]["future_ego_pose_iterations"] != str(
        tuple(range(5, 41, 5))
    ):
        raise ValueError("Expected 8 waypoints at 4 Hz from a 20 Hz log")
    names, groups, TIMES = load_index(ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    final = args.output / "actions.npy"
    marker = args.output / "actions.json"
    meta = dict(
        cache_id=cache_id(ROOT),
        views=list(VIEWS),
        source="future_waypoints",
        units="metres",
        offsets_s=[i / 4 for i in range(1, 9)],
        shape=[len(TIMES), 2, 8, 2],
    )
    if marker.exists():
        if json.loads(marker.read_text()) != meta or not final.is_file():
            raise ValueError("Incompatible existing actions")
        print("Actions already complete")
        return
    temp = final.with_suffix(f".{os.getpid()}.tmp")
    dest = np.lib.format.open_memmap(
        temp, mode="w+", shape=tuple(meta["shape"]), dtype=np.float32
    )
    start = time.monotonic()
    seen = np.zeros(len(TIMES), dtype=bool)
    with mp.get_context("fork").Pool(args.workers) as pool:
        jobs = sorted(
            zip(names.tolist(), groups, strict=True), key=lambda x: -len(x[1])
        )
        for n, (ids, wp) in enumerate(pool.imap_unordered(read_actions, jobs), 1):
            dest[ids] = wp
            seen[ids] = True
            if n in (1, 10) or n % 250 == 0:
                print(
                    "actions",
                    n,
                    "/",
                    len(names),
                    "anchors",
                    int(seen.sum()),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    if not seen.all():
        raise ValueError("Missing actions")
    dest.flush()
    os.replace(temp, final)
    temp = marker.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(meta, indent=2))
    os.replace(temp, marker)
    print("COMPLETE", len(TIMES))


if __name__ == "__main__":
    main()
