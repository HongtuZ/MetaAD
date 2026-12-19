"""Check all route files, both views, transfers, actions and cached rewards."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from build_rl_cache import FIELDS, dtype
from reward_arrow.actions import load_index


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(i):
    name = names[i]
    ids = groups[i]
    n = len(ids)
    path = root / "routes" / (name + ".npy")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = dtype(n)
    if vision_only:
        expected = np.dtype([d for d in expected.descr if d[0] != "radar"])
    check(x.dtype == expected and x.shape == (), name)
    check(
        np.array_equal(x["state_index"], ids)
        and np.array_equal(x["timestamp_us"], times[ids]),
        name,
    )
    check(
        x["truncated"].sum() == 1 and x["truncated"][-1] and not x["terminated"].any(),
        name,
    )
    audit = routes[i]
    check(
        audit["name"] == name
        and audit["transitions"] == n - 1
        and audit["record_batch"] == i,
        name,
    )
    check(abs(x["reward"].sum(dtype=np.float64) - audit["aligned_return"]) < 1e-4, name)
    check(
        np.allclose(
            x["reward"],
            x["progress_reward"]
            - x["event_cost"]
            - x["low_speed_cost"]
            - x["missed_bypass_cost"],
            atol=1e-6,
        ),
        name,
    )
    check(not x["history_mask"][:, 0].any() and x["history_mask"][:, 1:].all(), name)
    for k in FIELDS:
        if vision_only and k == "radar":
            continue
        v = x[k]
        if v.dtype.kind == "f":
            check(np.isfinite(v).all(), (name, k))
        if k in ("scene_features", "cached_bev"):
            check(not ((v & 0x7F80) == 0x7F80).any(), (name, k))
    return np.array(
        [
            n - 1,
            path.stat().st_size,
            np.sum(x["reward"] < 0),
            x["event_count"].sum(),
            np.sum(~x["lane_geometry_available"]),
        ],
        dtype=np.int64,
    )


def main():
    global root, names, groups, times, routes, vision_only
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = args.root
    meta = json.loads((root / "manifest.json").read_text())
    vision_only = meta.get("vision_only", False)
    for filename, key in [
        ("actor.pth", "initial_sha256"),
        ("config.yaml", "config_sha256"),
    ]:
        check(
            hashlib.sha256((root / "init" / filename).read_bytes()).hexdigest()
            == meta[key],
            key,
        )
    names, groups, times = load_index(root)
    routes = [json.loads(s) for s in (root / "routes.jsonl").read_text().splitlines()]
    check(
        len(names) == len(routes) == meta["routes"] and len(times) == meta["anchors"],
        "index",
    )
    totals = np.zeros(5, dtype=np.int64)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(verify, range(len(names))), 1):
            totals += result
            if i % 1000 == 0:
                print("verified", i, flush=True)
    summary = json.loads((root / "rewards.json").read_text())["totals"]
    expected = [
        meta["transitions"],
        meta["bytes"],
        summary["negative_transitions"],
        summary["aligned_events"],
        summary["incomplete_geometry"],
    ]
    check(totals.tolist() == expected, (totals, expected))
    print(
        "VERIFIED routes, transitions, bytes, negatives, events, incomplete geometry",
        len(names),
        *totals,
    )


if __name__ == "__main__":
    main()
