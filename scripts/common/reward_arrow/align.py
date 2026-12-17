"""Align raw rewards to pairs of consecutive cached frames without crossing routes."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
from actions import VIEWS, cache_id, load_index

PARTS = ("progress_reward", "event_cost", "low_speed_cost", "missed_bypass_cost")
SUMS = (
    "reward",
    *PARTS,
    "raw_progress_delta_m",
    "offroad_excluded_m",
    "restored_progress_m",
)


def action_array(x):
    if x.shape[1:] != (8, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid waypoint action")
    xy = pa.FixedSizeListArray.from_arrays(
        pa.array(np.ascontiguousarray(x, dtype=np.float32).reshape(-1)), 2
    )
    return pa.FixedSizeListArray.from_arrays(xy, 8)


def accumulate(x, idx):
    return np.diff(np.r_[0.0, np.cumsum(x, dtype=np.float64)][idx])


def align(name, log_id, ids, times, actions, t):
    config = json.loads(t.schema.metadata[b"reward_config"])

    def col(k):
        return t[k].to_numpy()

    def check(ok, what):
        if not ok:
            raise ValueError(f"{name}: {what}")

    a, b = col("timestamp_us"), col("next_timestamp_us")
    check(
        len(a) > 0 and np.array_equal(a[1:], b[:-1]) and np.all(b - a == 50_000),
        "noncontiguous raw timestamps",
    )
    check(
        t["route_id"][0].as_py() == name
        and Path(config["source"]).name == name
        and np.array_equal(col("frame"), np.arange(len(a)))
        and np.array_equal(col("next_frame"), np.arange(1, len(a) + 1)),
        "route or frame mismatch",
    )
    bounds = np.r_[a, b[-1]]
    ts = times[ids]
    idx = np.searchsorted(bounds, ts)
    check(
        np.all(idx < len(bounds))
        and np.array_equal(bounds[idx], ts)
        and np.all(np.diff(idx) == 5),
        "invalid anchor times",
    )
    check(len(ids) >= 2, "too few anchors")
    n = len(ids) - 1
    end = np.zeros(n, dtype=bool)
    end[-1] = True
    rows = dict(
        log_id=np.full(n, log_id, np.int32),
        state_index=ids[:-1],
        next_state_index=ids[1:],
        timestamp_us=ts[:-1],
        next_timestamp_us=ts[1:],
        dt_s=np.diff(ts) * 1.0e-6,
        start_frame=idx[:-1],
        next_frame=idx[1:],
        raw_steps=np.diff(idx),
        terminated=np.zeros(n, dtype=bool),
        truncated=end,
    )
    raw = col("reward")
    parts = [col(k) for k in PARTS]
    check(
        np.allclose(raw, parts[0] - sum(parts[1:]), atol=1e-8, rtol=1e-7),
        "inconsistent reward terms",
    )
    check(
        np.allclose(np.cumsum(raw), col("cumulative_reward"), atol=1e-7, rtol=1e-7),
        "invalid cumulative return",
    )
    for k in SUMS:
        v = col(k)
        check(np.isfinite(v).all(), f"nonfinite {k}")
        rows[k] = accumulate(v, idx)
    check(
        np.allclose(
            rows["progress_reward"],
            config["weights"]["progress_per_meter"]
            * (
                rows["raw_progress_delta_m"]
                - rows["offroad_excluded_m"]
                + rows["restored_progress_m"]
            ),
            rtol=1e-7,
            atol=1e-8,
        ),
        "progress mismatch",
    )
    rows["cumulative_reward"] = np.cumsum(rows["reward"])
    for k in ("outside", "wrong_direction", "can_bypass_now"):
        rows[k] = accumulate(col(k), idx) > 0
    rows["lane_geometry_available"] = accumulate(
        col("lane_geometry_available"), idx
    ) == np.diff(idx)
    events = np.fromiter(
        (
            0 if s in ("[]", "", None) else len(json.loads(s))
            for s in t["events_json"].to_pylist()
        ),
        dtype=np.int32,
    )
    rows["event_count"] = accumulate(events, idx).astype(np.int32)
    for j, k in enumerate(("action", "action_perturbated_view")):
        rows[k] = action_array(actions[ids[:-1], j])
    summary = dict(
        name=name,
        record_batch=log_id,
        map_source=config["map_source"],
        raw_steps=len(a),
        transitions=n,
        prefix_steps=int(idx[0]),
        suffix_steps=int(len(a) - idx[-1]),
        raw_return=float(raw.sum()),
        prefix_return=float(raw[: idx[0]].sum()),
        suffix_return=float(raw[idx[-1] :].sum()),
        aligned_return=float(rows["reward"].sum()),
        events=int(events.sum()),
        aligned_events=int(rows["event_count"].sum()),
    )
    check(
        np.isclose(
            summary["raw_return"],
            summary["prefix_return"]
            + summary["aligned_return"]
            + summary["suffix_return"],
            rtol=1.0e-8,
            atol=1.0e-7,
        ),
        "return mismatch",
    )
    return pa.record_batch(rows), summary, config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output
    names, groups, times = load_index(args.cache)
    meta = json.loads((out / "actions.json").read_text())
    actions = np.load(out / "actions.npy", mmap_mode="r", allow_pickle=False)
    if not (
        meta["cache_id"] == cache_id(args.cache)
        and meta["views"] == list(VIEWS)
        and actions.shape == (len(times), 2, 8, 2)
        and actions.dtype == np.float32
        and np.isfinite(actions).all()
    ):
        raise ValueError("Action mismatch")
    totals = Counter()
    maps = Counter()
    versions = {}
    start = time.monotonic()
    temp = [
        out / f".{path}.{os.getpid()}.tmp"
        for path in ("transitions.arrow", "routes.jsonl", "summary.json")
    ]
    try:
        with temp[1].open("w") as audit, pa.OSFile(str(temp[0]), "wb") as f:
            for i, (name, ids) in enumerate(zip(names, groups, strict=True)):
                path = out / "raw" / f"{name}_rewards.arrow"
                with pa.memory_map(str(path), "r") as source:
                    batch, s, config = align(
                        name,
                        i,
                        ids,
                        times,
                        actions,
                        pa.ipc.open_file(source).read_all(),
                    )
                if i == 0:
                    weights = config["weights"]
                    schema = batch.schema.with_metadata(
                        {
                            b"action_config": json.dumps(meta).encode(),
                            b"weights": json.dumps(weights).encode(),
                        }
                    )
                    writer = pa.ipc.new_file(f, schema)
                town = name.split("_")[0]
                if (
                    config["weights"] != weights
                    or versions.setdefault(town, config["version"]) != config["version"]
                ):
                    raise ValueError("Mixed reward configuration")
                writer.write_batch(batch)
                audit.write(json.dumps(s) + "\n")
                maps[s["map_source"]] += 1
                totals.update(
                    {
                        k: v
                        for k, v in s.items()
                        if k not in ("name", "record_batch", "map_source")
                    }
                )
                for k in PARTS:
                    totals[k] += float(batch.column(k).to_numpy().sum())
                totals["negative_transitions"] += int(
                    (batch.column("reward").to_numpy() < 0).sum()
                )
                totals["incomplete_geometry"] += int(
                    (
                        ~batch.column("lane_geometry_available").to_numpy(
                            zero_copy_only=False
                        )
                    ).sum()
                )
                if i % 1000 == 0:
                    print(
                        "Aligned",
                        i + 1,
                        "of",
                        len(names),
                        "seconds",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            writer.close()
        if (
            totals["transitions"] != len(times) - len(names)
            or totals["raw_steps"]
            != totals["transitions"] * 5
            + totals["prefix_steps"]
            + totals["suffix_steps"]
        ):
            raise ValueError("Coverage mismatch")
        result = dict(
            cache=str(args.cache.resolve()),
            routes=len(names),
            anchors=len(times),
            maps=maps,
            versions=versions,
            weights=weights,
            action=meta,
            totals=totals,
        )
        temp[2].write_text(json.dumps(result, indent=2) + "\n")
        for tmp, name in zip(
            temp, ("transitions.arrow", "routes.jsonl", "summary.json"), strict=True
        ):
            os.replace(tmp, out / name)
        print("COMPLETE", dict(totals))
    finally:
        for path in temp:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
