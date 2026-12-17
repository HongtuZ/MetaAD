"""Pack standalone route shards for offline RL. No source lookup during training."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow as pa
import yaml
from reward_arrow.actions import VIEWS, cache_id, load_index

from lead.cache.codec import decode_tensor
from lead.cache.lmdb_backend import open_log_read_env

FIELDS = dict(
    cached_bev=(512, 10, 12),
    scene_features=(2048,),
    history_states=(7,),
    history_actions=(3,),
    history_mask=(),
    radar=(300, 5),
    speed=(),
    target_point=(2,),
    previous_target_point=(2,),
    next_target_point=(2,),
    route=(10, 2),
    target_speed=(),
    brake=(),
    scene_targets=(5,),
    active_scenario_id=(),
    future_waypoints=(8, 2),
)
TYPES = dict(
    cached_bev="u2", scene_features="u2", history_mask="?", active_scenario_id="i8"
)
LABELS = dict(
    reward="f4",
    terminated="?",
    truncated="?",
    lane_geometry_available="?",
    event_count="i4",
    progress_reward="f4",
    event_cost="f4",
    low_speed_cost="f4",
    missed_bypass_cost="f4",
)
HISTORY = ("scene_features", "history_states", "history_actions", "history_mask")


def dtype(n):
    spec = [(k, TYPES.get(k, "f4"), (2, n, *shape)) for k, shape in FIELDS.items()]
    return np.dtype(
        spec
        + [(k, kind, (n - 1,)) for k, kind in LABELS.items()]
        + [("timestamp_us", "i8", (n,)), ("state_index", "i8", (n,))]
    )


def init_worker():
    global reader
    reader = pa.ipc.open_file(
        pa.memory_map(str(args.rewards / "transitions.arrow"), "r")
    )


def pack(i):
    try:
        name = str(names[i])
        path = args.root / "routes" / (name + ".npy")
        ids = groups[i]
        n = len(ids)
        dt = dtype(n)
        if path.exists():
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            if x.dtype != dt or not np.array_equal(x["state_index"], ids):
                raise ValueError("wrong shard")
            return path.stat().st_size, None
        batch = reader.get_batch(i)

        def column(k):
            return batch.column(k).to_numpy(zero_copy_only=False)

        for k, expected in [
            ("log_id", np.full(n - 1, i)),
            ("state_index", ids[:-1]),
            ("next_state_index", ids[1:]),
            ("timestamp_us", times[ids[:-1]]),
            ("next_timestamp_us", times[ids[1:]]),
        ]:
            if not np.array_equal(column(k), expected):
                raise ValueError((name, k))
        data = np.empty((), dtype=dt)
        data["state_index"] = ids
        data["timestamp_us"] = times[ids]
        for k in LABELS:
            data[k] = column(k)
        if (
            not np.isfinite(data["reward"]).all()
            or data["truncated"].sum() != 1
            or not data["truncated"][-1]
        ):
            raise ValueError("invalid transition")
        for j, view in enumerate(VIEWS):
            wp = (
                batch.column(("action", "action_perturbated_view")[j])
                .values.values.to_numpy()
                .reshape(-1, 8, 2)
            )
            row = {k: data[k][j] for k in FIELDS}
            with open_log_read_env(args.cache / view / name) as env, env.begin() as txn:
                for t, stamp in enumerate(times[ids]):
                    prefix = f"{stamp}/".encode()
                    for k, dest in row.items():
                        v = decode_tensor(txn.get(prefix + k.encode()))
                        dest[t] = v[-1] if k in HISTORY else v
                        if k == "history_mask" and (
                            v.sum() > t
                            or not np.array_equal(
                                v[-min(t + 1, len(v)) :],
                                dest[max(0, t - len(v) + 1) : t + 1],
                            )
                        ):
                            raise ValueError((t, "discontinuous context"))
                        if (
                            k in ("history_states", "scene_features", "history_actions")
                            and t
                            and t % 16 == 0
                        ):
                            # Check a full overlapping window before removing duplicates.
                            if not np.array_equal(v, dest[t + 1 - len(v) : t + 1]):
                                raise ValueError((t, k, "history mismatch"))
            if not np.array_equal(row["future_waypoints"][:-1], wp):
                raise ValueError((view, "waypoint mismatch"))
            for k, v in row.items():
                if v.dtype.kind == "f" and not np.isfinite(v).all():
                    raise ValueError((k, "nonfinite"))
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        with temp.open("wb") as f:
            np.save(f, data, allow_pickle=False)
        os.replace(temp, path)
        return path.stat().st_size, None
    except Exception:
        return 0, (str(names[i]), traceback.format_exc())


def main():
    global args, names, groups, times
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "rewards", "root", "initial"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    names, groups, times = load_index(args.cache)
    summary = json.loads((args.rewards / "summary.json").read_text())
    if summary["action"]["cache_id"] != cache_id(args.cache) or summary["action"][
        "views"
    ] != list(VIEWS):
        raise ValueError("Wrong source cache")
    if summary["totals"]["transitions"] != len(times) - len(names):
        raise ValueError("Wrong reward count")

    def digest(path):
        with path.open("rb") as f:
            h = hashlib.sha256()
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
            return h.hexdigest()

    meta = dict(
        format="lead-rl-1",
        routes=len(names),
        anchors=len(times),
        transitions=len(times) - len(names),
        views=list(VIEWS),
        backbone_sha256=yaml.safe_load((args.cache / "manifest.yaml").read_text())[
            "cache_finger_print"
        ]["backbone_sha256"],
        source_id=cache_id(args.cache),
        reward_sha256=digest(args.rewards / "transitions.arrow"),
        initial_sha256=digest(args.initial),
        config_sha256=digest(args.initial.parent / "config.yaml"),
    )
    header = root / "build.json"
    if header.exists():
        if json.loads(header.read_text()) != meta:
            raise ValueError("Different sources, select an empty cache")
    elif any(x.name != ".lock" for x in root.iterdir()):
        raise ValueError("Not a build directory")
    else:
        header.write_text(json.dumps(meta, indent=2))
    (root / "routes").mkdir(exist_ok=True)
    (root / "init").mkdir(exist_ok=True)
    for src, dst in [
        (args.initial, "init/actor.pth"),
        (args.initial.parent / "config.yaml", "init/config.yaml"),
        (args.cache / "index.npz", "index.npz"),
        (args.rewards / "summary.json", "rewards.json"),
        (args.rewards / "routes.jsonl", "routes.jsonl"),
    ]:
        if not (root / dst).exists():
            shutil.copyfile(src, root / (dst + ".tmp"))
            os.replace(root / (dst + ".tmp"), root / dst)
    start = time.monotonic()
    size = errors = 0
    print("Building", meta, flush=True)
    with mp.get_context("fork").Pool(args.workers, initializer=init_worker) as pool:
        for done, (n, err) in enumerate(
            pool.imap_unordered(pack, range(len(names))), 1
        ):
            size += n
            if err:
                errors += 1
                if errors <= 5:
                    print("ERROR", *err, flush=True)
                if errors == 20:
                    raise RuntimeError("Repeated failures")
            if done in (1, 10) or done % 200 == 0 or done == len(names):
                print(
                    done,
                    len(names),
                    round(size / 1e9, 2),
                    "GB",
                    errors,
                    "errors",
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
    if errors:
        raise RuntimeError(f"{errors} routes failed")
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(dict(meta, bytes=size), indent=2))
    os.replace(tmp, root / "manifest.json")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
