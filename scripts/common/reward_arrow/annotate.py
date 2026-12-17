"""Batch 20 Hz annotation using the LEAD reward rules supplied with the project."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import calculate_reward as reference
import numpy as np
import pyarrow as pa
from maps import load_map
from scipy.spatial import cKDTree

ROAD = None
WEIGHTS = None
OUTPUT = None
VERSION = None


def annotate(route):
    target = OUTPUT / (route.name + "_rewards.arrow")
    try:
        if target.exists():
            with pa.memory_map(str(target), "r") as f:
                reader = pa.ipc.open_file(f)
                info = json.loads(reader.schema.metadata[b"reward_config"])
                if info.get("version") != VERSION or info["source"] != str(route):
                    raise ValueError("Incompatible prior labels, choose another output")
                return reader.get_batch(0).num_rows, None
        data = reference.load_route(route)
        times = data["times"]
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("Timestamps must increase")
        rc, length = reference.read_progress(data)
        events, lanes, context = reference.detect_from_logs(data, ROAD, WEIGHTS)
        rows = list(
            reference.compute_rows(
                route.name, times, rc, length, events, lanes, context, WEIGHTS
            )
        )
        if len(rows) != len(times) - 1 or not np.isfinite(
            rows[-1]["cumulative_reward"]
        ):
            raise ValueError("Invalid rewards")
        meta = dict(
            version=VERSION,
            weights=WEIGHTS,
            source=str(route),
            map=str(ROAD.path),
            map_source=ROAD.summary()["format"],
            route_length_m=length,
            events_at_frame_zero=[e["event_id"] for e in events if e["frame"] == 0],
        )
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        reference.write_rewards(tmp, rows, meta)
        os.replace(tmp, target)
        return len(rows), None
    except Exception:
        return 0, (str(route), traceback.format_exc())


def main():
    global ROAD, OUTPUT, WEIGHTS, VERSION
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--towns", nargs="+")
    args = p.parse_args()
    OUTPUT = args.output.resolve() / "raw"
    OUTPUT.mkdir(exist_ok=True, parents=True)
    WEIGHTS = reference.read_weights(args.weights)
    with np.load(args.cache / "index.npz", allow_pickle=False) as idx:
        names = idx["names"].tolist()
        counts = np.bincount(idx["logs"])
    routes = {
        d.name: d
        for d in (args.data.resolve() / "logs/normal_view").glob("*/*")
        if d.is_dir()
    }
    if not set(names) <= routes.keys() or len(set(names)) != len(names):
        raise ValueError("Cannot uniquely match cache log names")
    towns = sorted({n.split("_")[0] for n in names})
    failed = 0
    for town in args.towns or towns:
        if town not in towns:
            raise ValueError(town)
        lock = (OUTPUT.parent / (town + ".lock")).open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [
            routes[n]
            for _, n in sorted(zip(counts, names, strict=True), reverse=True)
            if n.startswith(town + "_")
        ]
        start = time.monotonic()
        print("Loading", town, len(jobs), flush=True)
        ROAD = load_map(town, args.maps, args.data)
        for key in ("red_lines", "red_geometry_failures"):
            records = getattr(ROAD, key)
            setattr(
                ROAD,
                key + "_tree",
                cKDTree([r["center"] for r in records]) if records else None,
            )
        VERSION = hashlib.sha256(
            json.dumps(
                [1, WEIGHTS, str(ROAD.path), ROAD.path.stat().st_size], sort_keys=True
            ).encode()
        ).hexdigest()
        print(
            "Map ready",
            town,
            len(ROAD.lanes),
            len(ROAD.red_lines),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        size = errors = 0
        with mp.get_context("fork").Pool(min(len(jobs), args.workers)) as pool:
            for done, (count, err) in enumerate(pool.imap_unordered(annotate, jobs), 1):
                if err:
                    errors += 1
                    print("ERROR", err[0], err[1], flush=True)
                size += count
                if done in (1, 10, len(jobs)) or done % 100 == 0:
                    print(
                        town,
                        done,
                        "/",
                        len(jobs),
                        "transitions",
                        size,
                        "errors",
                        errors,
                        "elapsed",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
        failed += errors
        ROAD = None
        lock.close()
    if failed:
        raise SystemExit(f"{failed} routes failed")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
