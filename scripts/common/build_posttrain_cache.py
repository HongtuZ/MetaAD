"""Build a complete, resumable LMDB store from frozen BEV + original labels."""

import argparse
import fcntl
import json
import logging
import multiprocessing as mp
import shutil
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pyarrow
import torch

from lead.api.scene_loading_spec import SceneLoadingSpec
from lead.cache.cache_store import (
    CacheStoreWriter,
    encode_tensor,
    read_manifest,
    write_manifest,
)
from lead.cache.lmdb_backend import open_log_read_env
from lead.policy.transfuser.dataloader.frozen_bev import VIEWS, atomic_save
from lead.policy.transfuser.dataloader.posttrain_cache import (
    fingerprint,
    index_digest,
    pack_features,
)
from lead.policy.transfuser.transfuser import Transfuser
from lead.training.run_config import initialize_config


def setup():
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(2)


def build_view(indices, log, view, writer, source):
    """Reuse contiguous history across overlapping windows of the same rig."""
    ds, times = DATASET, TIMES
    loader = ds._scene_loader
    c = ds.lead_config.policy.transfuser
    length = c.meta_history_ticks
    perturb = view == VIEWS[1]
    parts = [ds._sample_parts[k] for k in ds._computed_part_names]
    spec = SceneLoadingSpec.union(part.reads for part in parts)
    fast = replace(spec, driving_history_length=0)
    # The rig transform is constant within a log. Preserve the original
    # continuity checks. Before a gap use the canonical per-anchor path.
    last = int(indices[-1])
    tick = loader._tick_duration_us
    span = int(times[last] - times[indices[0]]) // tick + length
    suffix = loader.read(
        last, perturb, SceneLoadingSpec(driving_history_length=span)
    ).driving_history
    codecs = ds.cached_tensor_codecs()
    expected = None
    nbytes = 0
    for index in indices:
        i = int(index)
        stamp = int(times[i])
        age, remainder = divmod(int(times[last]) - stamp, tick)
        if not remainder and age + length <= len(suffix):
            scene = loader.read(i, perturb, fast)
            end = len(suffix) - age
            scene.driving_history = suffix[end - length : end]
        else:
            scene = loader.read(i, perturb, spec)
        row = {}
        for part in parts:
            row.update(part.builds(scene))
        entry = ds.frozen_store.lookup(log, view, stamp, c.driving_history_length)
        row["history_mask"][: c.driving_history_length - entry.pop("valid_steps")] = (
            False
        )
        row.update(entry)
        pack_features(row)
        key = str(stamp)
        for name in codecs:
            blob = source.get(f"{key}/{name}".encode())
            if blob is None:
                raise KeyError((log, view, stamp, name))
            nbytes += writer.write(view, log, key, name, blob)
        for name, value in row.items():
            codec = "zlib" if name.startswith("radar") else "raw"
            nbytes += writer.write(view, log, key, name, encode_tensor(value, codec))
        if expected is None:
            expected = codecs | {
                k: ("zlib" if k.startswith("radar") else "raw") for k in row
            }
        if row.keys() != expected.keys() - codecs.keys():
            raise ValueError(f"Inconsistent fields {log}/{view}/{key}")
    return expected, nbytes


def build_log(job):
    log, indices = job
    marker = ROOT / "completed" / (log + ".json")
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["n"] == len(indices) and all(
            (ROOT / v / log / "data.mdb").is_file() for v in VIEWS
        ):
            return len(indices), saved["codecs"], 0
    writer = CacheStoreWriter(ROOT)
    size = 0
    codecs = None
    try:
        for view in VIEWS:
            labels = open_log_read_env(SOURCE / view / log)
            try:
                with labels.begin() as txn:
                    fields, n = build_view(indices, log, view, writer, txn)
            finally:
                labels.close()
            size += n
            if codecs is not None and fields != codecs:
                raise ValueError(f"View schema mismatch {log}")
            codecs = fields
    finally:
        writer.close()
    # Check the record count after close, before publishing a completion marker.
    for view in VIEWS:
        env = open_log_read_env(ROOT / view / log)
        try:
            if env.stat()["entries"] != len(codecs) * len(indices):
                raise ValueError(f"Unexpected record count {log}/{view}")
        finally:
            env.close()
    atomic_save(marker, {"n": len(indices), "codecs": codecs})
    return len(indices), codecs, size


def build(args):
    global DATASET, TIMES, ROOT, SOURCE
    setup()
    cfg = initialize_config()
    c = cfg.policy.transfuser
    if (
        not c.frozen_bev_cache
        or not c.use_meta_planning_decoder
        or not c.meta_use_scene_context
        or not c.driving_history_length
        or not cfg.training.data.read_from_cache_store
        or getattr(c, "posttrain_cache", "")
    ):
        raise ValueError(
            "Build from a frozen BEV dataset with the original label store"
        )
    ROOT = args.root.resolve()
    SOURCE = Path(c.cache_store_root).resolve()
    if ROOT in (SOURCE, Path(c.frozen_bev_cache).resolve()):
        raise ValueError("Posttrain store must be separate from the inputs")
    model = Transfuser(cfg)
    model.prepare_for_training()
    state = torch.load(
        cfg.training.experiment.initial_weights_file,
        map_location="cpu",
        weights_only=True,
    )
    model.backbone.load_state_dict(
        {
            k.removeprefix("backbone."): v
            for k, v in state.items()
            if k.startswith("backbone.")
        },
        strict=True,
    )
    DATASET = model.build_dataset()
    if set(DATASET._cached_part_names) != {"privileged_targets"}:
        raise ValueError("Original privileged target store is required")
    scenes = DATASET._scene_loader.scenes
    names, logs, TIMES = scenes.anchor_columns()
    names = np.asarray(names, dtype=str)
    logs, TIMES = np.asarray(logs), np.asarray(TIMES)
    if len(set(names)) != len(names) or not len(logs):
        raise ValueError("Expected unique recording names and a nonempty index")
    order = np.lexsort((TIMES, logs))
    groups = np.split(order, np.flatnonzero(np.diff(logs[order])) + 1)
    jobs = [(str(names[logs[g[0]]]), g) for g in groups]
    if any(
        Path(log).name != log
        or log in ("", ".", "..")
        or np.any(np.diff(TIMES[g]) <= 0)
        for log, g in jobs
    ):
        raise ValueError("Invalid log or duplicate anchor")
    if not all(
        DATASET._scene_loader.has_perturbated_sensor_view(i) for i in range(len(logs))
    ):
        raise ValueError("This dual-view store requires both views")
    fp = fingerprint(cfg, DATASET.cache_finger_print, DATASET.frozen_store.digest)
    fp["index_sha256"] = index_digest(names, logs, TIMES)
    header = ROOT / "build.json"
    if header.exists():
        if json.loads(header.read_text()) != fp:
            raise ValueError("Incompatible build. Select a new output directory.")
    elif any(p.name != ".lock" for p in ROOT.iterdir()):
        raise ValueError("Refusing to write into an unrelated directory")
    atomic_save(header, fp)
    # Carry the verified backbone and its config with the complete store.
    # The training launcher can now run without the per-log BEV shards.
    init = ROOT / "init"
    init.mkdir(exist_ok=True)
    weights = Path(cfg.training.experiment.initial_weights_file)
    for src, name in (
        (weights, "model_backbone.pth"),
        (weights.parent / "config.yaml", "config.yaml"),
    ):
        tmp = init / (name + ".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(init / name)
    if read_manifest(ROOT) is not None:
        if read_manifest(ROOT)["cache_finger_print"] != fp:
            raise ValueError("Cache manifest mismatch")
        print("Already complete", ROOT)
        return
    (ROOT / "completed").mkdir(exist_ok=True)
    np.savez(ROOT / "index.tmp.npz", names=names, logs=logs, times=TIMES)
    (ROOT / "index.tmp.npz").replace(ROOT / "index.npz")
    print(
        f"START logs={len(jobs)} anchors={len(logs)} workers={args.workers} views={VIEWS}",
        flush=True,
    )
    start = time.monotonic()
    samples = total_bytes = 0
    schema = None
    # Share the immutable anchor index via copy-on-write. No source LMDB is
    # opened before fork. Each child owns both output views of one log.
    jobs.sort(key=lambda x: -len(x[1]))
    with mp.get_context("fork").Pool(args.workers, initializer=setup) as pool:
        for done, (n, fields, size) in enumerate(
            pool.imap_unordered(build_log, jobs), 1
        ):
            if schema is not None and fields != schema:
                raise ValueError("Inconsistent tensor schema across recordings")
            schema = fields
            samples += n
            total_bytes += size
            if done <= 4 or done % 25 == 0 or done == len(jobs):
                rate = samples / (time.monotonic() - start)
                print(
                    f"logs={done}/{len(jobs)} anchors={samples}/{len(logs)} rate={rate:.1f}/s eta={(len(logs) - samples) / rate / 60:.1f}min new={total_bytes / 1e9:.2f}GB",
                    flush=True,
                )
    if samples != len(logs) or not schema:
        raise RuntimeError("Index coverage mismatch")
    write_manifest(ROOT, dict(views=list(VIEWS), tensors=schema, cache_finger_print=fp))
    print("COMPLETE", ROOT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.WARNING)
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)
