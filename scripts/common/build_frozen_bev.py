"""Build normal and perturbed BF16 BEV shards from the official backbone."""

import argparse
import fcntl
import json
import logging
import shutil
import time
from pathlib import Path

import imagecodecs
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lead.api.scene_loading_spec import SceneLoadingSpec
from lead.policy.transfuser.dataloader.dataset import TransfuserDataset
from lead.policy.transfuser.dataloader.features import stitch_cameras
from lead.policy.transfuser.dataloader.frozen_bev import (
    VIEWS,
    atomic_save,
    backbone_digest,
    shard_path,
    signature,
)
from lead.policy.transfuser.transfuser import Transfuser
from lead.training.run_config import initialize_config


def decode_rgb(payload: bytes) -> np.ndarray:
    return imagecodecs.jpeg8_decode(payload, outcolorspace="RGB")


class Captures(Dataset):
    """Workers read only camera inputs and the existing view-specific raster."""

    def __init__(self, ds: TransfuserDataset):
        self.ds = ds

    def __getitem__(self, item):
        index, view = item
        ds = self.ds
        ds.prepare_read()
        log, key = ds.sample_cache_address(index)
        assert ds._cache_reader is not None
        entry = ds._cache_reader.read(view, log, key, ["rasterized_lidar"])
        if entry is None:
            raise KeyError(f"Missing raster {log}/{view}/{key}")
        scene = ds._scene_loader.read(
            index, view == VIEWS[1], SceneLoadingSpec(rgb_tick_ages=(0,))
        )
        return stitch_cameras(scene.cameras), entry["rasterized_lidar"]


def jobs_for(ds, root, digest, limit):
    names, logs, times = ds._scene_loader.scenes.anchor_columns()
    order = np.lexsort((times, logs))
    cuts = np.flatnonzero(np.diff(logs[order])) + 1
    groups = np.split(order, cuts)
    if limit:
        groups = groups[:limit]
    jobs = []
    for indices in groups:
        log = names[logs[indices[0]]]
        if not ds._scene_loader.has_perturbated_sensor_view(int(indices[0])):
            raise ValueError(f"Missing perturbation for {log}")
        stamps = torch.as_tensor(times[indices], dtype=torch.long)
        for view in VIEWS:
            path = shard_path(root, log, view)
            if path.exists():
                saved = torch.load(
                    path, weights_only=True, mmap=True, map_location="cpu"
                )
                if (
                    saved["backbone_sha256"] != digest
                    or saved["view"] != view
                    or saved["log"] != log
                    or not torch.equal(saved["times"], stamps)
                    or len(saved["bev"]) != len(indices)
                    or len(saved["pooled"]) != len(indices)
                ):
                    raise ValueError(f"Incompatible shard {path}")
                continue
            jobs.append((log, view, indices, stamps, path))
    return jobs, len(groups), sum(map(len, groups))


class Batches:
    def __init__(self, jobs, size):
        self.jobs = jobs
        self.size = size

    def __iter__(self):
        for _, view, indices, _, _ in self.jobs:
            for start in range(0, len(indices), self.size):
                yield [(int(i), view) for i in indices[start : start + self.size]]


@torch.inference_mode()
def build(args, root):
    # Use the same config resolution and normalization patch as training.
    from lead.api import abstract_dataset

    abstract_dataset.decode_jpeg = decode_rgb
    cfg = initialize_config()
    c = cfg.policy.transfuser
    if (
        c.frozen_bev_cache
        or c.LTF
        or not c.use_planning_decoder
        or not cfg.training.data.read_from_cache_store
    ):
        raise ValueError(
            "Expected uncached planning model with the original raster store"
        )
    weights = Path(cfg.training.experiment.initial_weights_file or "")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = Transfuser(cfg)
    model.prepare_for_training()
    filtered = {k: v for k, v in state.items() if k.startswith("backbone.")}
    model.backbone.load_state_dict(
        {k.removeprefix("backbone."): v for k, v in filtered.items()}, strict=True
    )
    digest = backbone_digest(model.backbone)
    print("Loaded", len(filtered), "backbone tensors", digest, flush=True)
    ds = model.build_dataset()
    assert isinstance(ds, TransfuserDataset)
    header = {
        "signature": signature(cfg, ds.cache_finger_print),
        "backbone_sha256": digest,
        "limit_logs": args.limit_logs,
    }
    meta = root / "build.json"
    if meta.exists() and json.loads(meta.read_text()) != header:
        raise ValueError(
            "Different backbone, dataset or build scope. Choose a new cache path."
        )
    atomic_save(meta, header)
    for view in VIEWS:
        (root / view).mkdir(exist_ok=True)
    init = root / "init"
    init.mkdir(exist_ok=True)
    atomic_save(init / "model_backbone.pth", filtered)
    shutil.copyfile(weights.parent / "config.yaml", init / "config.yaml")
    jobs, logs, anchors = jobs_for(ds, root, digest, args.limit_logs)
    print(
        f"logs={logs} anchors={anchors} shards_to_build={len(jobs)} views={VIEWS}",
        flush=True,
    )
    total = sum(len(job[2]) for job in jobs)
    if jobs:
        loader = DataLoader(
            Captures(ds),
            batch_sampler=Batches(jobs, args.batch_size),
            num_workers=args.workers,
            pin_memory=True,
            prefetch_factor=2 if args.workers else None,
        )
        iterator = iter(loader)
        backbone = (
            model.backbone.eval()
            .requires_grad_(False)
            .to(device=torch.device("cuda"), memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
        )
        done = 0
        start = time.monotonic()
        for n, (log, view, indices, stamps, path) in enumerate(jobs, 1):
            parts = []
            for _ in range(0, len(indices), args.batch_size):
                rgb, raster = next(iterator)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    bev, _ = backbone(
                        {
                            "rgb": rgb.cuda(non_blocking=True),
                            "rasterized_lidar": raster.cuda(non_blocking=True),
                        }
                    )
                parts.append(bev.bfloat16().contiguous())
            grid = torch.cat(parts)
            if len(grid) != len(indices) or not torch.isfinite(grid).all():
                raise RuntimeError(f"Invalid BEV features {log}/{view}")
            pooled = Transfuser._pool_bev(grid).bfloat16()
            atomic_save(
                path,
                dict(
                    times=stamps,
                    bev=grid.cpu(),
                    pooled=pooled.cpu(),
                    view=view,
                    log=log,
                    backbone_sha256=digest,
                ),
            )
            done += len(indices)
            if n <= 4 or n % 20 == 0 or n == len(jobs):
                rate = done / (time.monotonic() - start)
                print(
                    f"shards={n}/{len(jobs)} frames={done}/{total} rate={rate:.1f}/s eta={(total - done) / rate / 60:.1f}min",
                    flush=True,
                )
    atomic_save(root / "manifest.json", dict(header, logs=logs, anchors=anchors))
    print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-logs", type=int, default=0)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.WARNING)
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args, args.root)
