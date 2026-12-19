"""Re-encode six-camera routes directly into a standalone offline RL store."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import imagecodecs
import numpy as np
import pyarrow as pa
import torch
import yaml
from reward_arrow.actions import load_index
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from lead.config import load_lead_config
from lead.policy.transfuser.dataloader.frozen_bev import backbone_digest
from lead.policy.transfuser.network.transfuser_backbone import TransfuserBackbone
from lead.policy.transfuser.utils import precision


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Images(IterableDataset):
    def __init__(self, jobs, cameras, batch):
        self.jobs, self.cameras, self.batch = jobs, cameras, batch

    def __iter__(self):
        worker = get_worker_info()
        jobs = self.jobs[worker.id :: worker.num_workers] if worker else self.jobs
        for i, view, path, times in jobs:
            columns = []
            for camera in self.cameras:
                f = path / ("camera." + camera + ".arrow")
                table = pa.ipc.open_file(str(f)).read_all()
                ticks = table[0].to_numpy()
                idx = np.searchsorted(ticks, times)
                if np.any(idx >= len(ticks)) or not np.array_equal(ticks[idx], times):
                    raise ValueError(f"Timestamp mismatch {f} {ticks[:4]} {times[:4]}")
                columns.append((table[1], idx))
            for start in range(0, len(times), self.batch):
                count = min(len(times) - start, self.batch)
                rgb = np.empty((count, 384, 2304, 3), np.uint8)
                for c, (column, idx) in enumerate(columns):
                    for j, t in enumerate(idx[start : start + count]):
                        rgb[j, :, 384 * c : 384 * (c + 1)] = imagecodecs.jpeg8_decode(
                            column[int(t)].as_py(), outcolorspace="RGB"
                        )
                yield i, view, start, torch.from_numpy(rgb).permute(0, 3, 1, 2)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ["source", "root", "initial"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--finalize", action="store_true")
    a = p.parse_args()
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
    src, root = a.source, a.root
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / f".rank{rank}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    names, groups, times = load_index(src)
    old = json.loads((src / "manifest.json").read_text())
    if a.finalize:
        meta = json.loads((root / "build.json").read_text())
        assert meta["initial_sha256"] == sha(a.initial) and meta[
            "config_sha256"
        ] == sha(a.initial.parent / "config.yaml")
        total = sum(
            (root / "routes" / (name + ".npy")).stat().st_size for name in names
        )
        meta["bytes"] = total
        (root / "manifest.tmp").write_text(json.dumps(meta, indent=2))
        os.replace(root / "manifest.tmp", root / "manifest.json")
        print("COMPLETE", meta)
        return
    torch.cuda.set_device(rank)
    config = a.initial.parent / "config.yaml"
    raw = yaml.safe_load(config.read_text())
    cfg = load_lead_config(loaded_config=raw, raise_on_unknown_key=False)
    c = cfg.policy.transfuser
    cameras = [cam.name.lower() for cam in c.input_cameras]
    assert c.LTF and not c.use_radar_detection and not cfg.expert.sensor_rig.use_radars
    assert cameras == [
        "pcam_l1",
        "pcam_l0",
        "pcam_f0",
        "pcam_r0",
        "pcam_r1",
        "pcam_b0",
    ], cameras
    state = torch.load(a.initial, weights_only=True, map_location="cpu")
    model = TransfuserBackbone(cfg)
    if c.norm_layers_in_fp32:
        precision.patch_norm_fp32(model)
    weights = {
        k.removeprefix("backbone."): v
        for k, v in state.items()
        if k.startswith("backbone.")
    }
    model.load_state_dict(weights, strict=True)
    digest = backbone_digest(model)
    print("loaded", rank, len(weights), digest, cameras, flush=True)
    model.eval().requires_grad_(False).to(
        device="cuda", memory_format=torch.channels_last
    )
    meta = dict(
        old,
        backbone_sha256=digest,
        initial_sha256=sha(a.initial),
        config_sha256=sha(config),
        vision_only=True,
        cameras=cameras,
        source_index_sha256=sha(src / "index.npz"),
    )
    meta.pop("bytes")
    with (root / ".init.lock").open("a") as init:
        fcntl.flock(init, fcntl.LOCK_EX)
        header = root / "build.json"
        if header.exists():
            if json.loads(header.read_text()) != meta:
                raise ValueError("Incompatible destination")
        else:
            if (root / "routes").exists():
                raise ValueError("Unexpected destination")
            (root / "init").mkdir(exist_ok=True)
            for k in ["index.npz", "routes.jsonl", "rewards.json"]:
                shutil.copyfile(src / k, root / k)
            shutil.copyfile(config, root / "init/config.yaml")
            shutil.copyfile(a.initial, root / "init/actor.pth")
            header.write_text(json.dumps(meta, indent=2))
        (root / "routes").mkdir(exist_ok=True)
    paths = {}
    for scenario in (src.parent / "logs/normal_view").iterdir():
        if scenario.is_dir():
            for d in scenario.iterdir():
                paths[d.name] = Path(scenario.name) / d.name
    jobs = []
    for i in range(rank, a.limit or len(names), world):
        name = names[i]
        if (root / "routes" / (name + ".npy")).exists():
            continue
        for view, label in enumerate(old["views"]):
            jobs.append(
                (i, view, src.parent / "logs" / label / paths[name], times[groups[i]])
            )
    loader = DataLoader(
        Images(jobs, cameras, a.batch),
        num_workers=a.workers,
        batch_size=None,
        pin_memory=True,
        prefetch_factor=2 if a.workers else None,
        in_order=False,
    )
    pending = {}
    done = frames = 0
    start_time = time.monotonic()
    total = sum(len(j[-1]) for j in jobs)
    print("rank", rank, "frames", total, flush=True)
    for i, v, start, rgb in loader:
        if i not in pending:
            old_data = np.load(src / "routes" / (names[i] + ".npy"), mmap_mode="r")
            assert np.array_equal(old_data["timestamp_us"], times[groups[i]])
            data = np.empty(
                (), dtype=np.dtype([d for d in old_data.dtype.descr if d[0] != "radar"])
            )
            for k in data.dtype.names:
                if k not in ("cached_bev", "scene_features"):
                    data[k] = old_data[k]
            pending[i] = (data, np.zeros((2, len(groups[i])), bool))
        data, done_mask = pending[i]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bev, _ = model({"rgb": rgb.cuda(non_blocking=True)})
        bev = bev.bfloat16().contiguous()
        pooled = torch.nn.functional.adaptive_avg_pool2d(bev, (2, 2)).flatten(1)
        sl = slice(start, start + len(rgb))
        assert not done_mask[v, sl].any()
        data["cached_bev"][v, sl] = bev.view(torch.uint16).cpu().numpy()
        data["scene_features"][v, sl] = pooled.view(torch.uint16).cpu().numpy()
        done_mask[v, sl] = True
        frames += len(rgb)
        if done_mask.all():
            if np.any(data["cached_bev"] & 0x7F80 == 0x7F80):
                raise ValueError(names[i])
            dest = root / "routes" / (names[i] + ".npy")
            tmp = dest.with_suffix(f".{rank}.tmp")
            with tmp.open("wb") as f:
                np.save(f, data, allow_pickle=False)
            os.replace(tmp, dest)
            del pending[i]
            done += 1
            if done <= 2 or done % 20 == 0:
                rate = frames / (time.monotonic() - start_time)
                print(
                    f"rank={rank} routes={done}/{len(jobs) // 2} frames={frames}/{total} rate={rate:.1f} eta={(total - frames) / rate / 60:.1f}min",
                    flush=True,
                )
    assert not pending and frames == total
    print("FINISHED", rank, done, flush=True)


if __name__ == "__main__":
    main()
