"""Offline waypoint TD3+BC. Run via scripts/common/offline_rl.sh train."""

import argparse
import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from lead.policy.transfuser.dataloader.rl_replay import Replay, move, states
from lead.policy.transfuser.network.offline_rl import (
    DEFAULT_INITIAL,
    Ensemble,
    actor_loss,
    backup,
    load_actor,
    lower_bound,
    polyak,
)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, default=DEFAULT_INITIAL)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    for name, default in dict(
        batch=256,
        workers=4,
        epochs=30,
        history=32,
        heads=5,
        delay=2,
        warmup=1000,
        seed=42,
        steps=0,
        log_every=50,
    ).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in dict(
        gamma=0.99,
        beta=1.0,
        alpha=2.5,
        tau=0.005,
        noise=0.2,
        noise_clip=0.5,
        actor_lr=1e-5,
        critic_lr=3e-4,
        aux_weight=0.1,
        perturb=0.5,
    ).items():
        p.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    p.add_argument("--gpu-replay", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--replay-batches", type=int, default=0, help="Batches per GPU bank (0 = auto)"
    )
    p.add_argument(
        "--replay-depth",
        type=int,
        default=None,
        help="Prefetch banks per GPU. 0 uses the free VRAM budget",
    )
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--backend", default="inductor")
    p.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Capture warmed-up learner steps on a side stream",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bootstrap-truncated", action="store_true")
    p.add_argument("--tsne", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    if a.replay_depth is None:
        a.replay_depth = 0 if a.cuda_graphs else 2
    if (
        min(a.batch, a.epochs, a.delay, a.history, a.log_every) < 1
        or min(
            a.workers,
            a.steps,
            a.warmup,
            a.beta,
            a.alpha,
            a.noise,
            a.noise_clip,
            a.aux_weight,
        )
        < 0
        or not 0 <= a.gamma <= 1
        or not 0 < a.tau <= 1
    ):
        p.error("Invalid RL parameters")
    return a


def setup():
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    return torch.device("cuda", local), dist.get_rank(), dist.get_world_size()


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def visualize(ds, actor, device, epoch, out, seed):
    from types import SimpleNamespace

    from train_meta_tsne import MetaPlanningTrainingModule

    rng = np.random.default_rng(seed + epoch)
    labels = []
    embeddings = []
    dec = actor.planning_decoder
    for log in rng.permutation(len(ds.names)):
        x = ds.shard(int(log))
        times = np.flatnonzero(
            np.convolve(
                x["history_mask"][0].astype(int),
                np.ones(ds.history, dtype=int),
                mode="full",
            )[: len(x["timestamp_us"])]
            == ds.history
        )
        if len(times) < 20:
            continue
        samples = torch.utils.data.default_collate(
            [ds.window(x, 0, int(t)) for t in rng.choice(times, 20, replace=False)]
        )
        data = {k: v.to(device) for k, v in samples.items()}
        data["scene_features"] = data["scene_features"].view(torch.bfloat16).float()
        z, _ = dec.encode_history(
            dec.build_states(data), data["history_actions"], data["history_mask"]
        )
        embeddings.append(z[:, -1].cpu())
        labels.append(ds.names[log])
        if len(labels) == 10:
            break
    if len(labels) != 10:
        raise RuntimeError("Need 10 routes with 20 complete windows")
    MetaPlanningTrainingModule._save_tsne(
        SimpleNamespace(current_epoch=epoch),
        torch.cat(embeddings).numpy(),
        labels,
        ds.history,
        seed + epoch,
        out / "task_z_tsne" / f"epoch_{epoch:04d}.png",
    )


def main(a, device, rank, world):
    from lead.training.run_config import to_serializable_dict

    torch.manual_seed(a.seed)
    ds = Replay(a.root, a.history, a.perturb)
    a.initial = a.initial.resolve(strict=True)
    actor, cfg, base = load_actor(a.root, ds.meta, a.history, a.initial)
    digest = hashlib.sha256()
    with a.initial.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    a.initial_sha256 = digest.hexdigest()
    if rank == 0:
        loaded, fresh = actor.initialization_counts
        print(
            f"Initial weights {a.initial} sha256={a.initial_sha256} loaded planner/radar={loaded} fresh meta={fresh} resume={a.resume}",
            flush=True,
        )
    actor = actor.to(device).train()
    critic = Ensemble(2048 + 7 + cfg.policy.transfuser.meta_latent_dim, a.heads).to(
        device
    )
    target_actor = copy.deepcopy(actor).eval().requires_grad_(False)
    target_critic = copy.deepcopy(critic).eval().requires_grad_(False)
    optim_a = torch.optim.AdamW(actor.planning_decoder.parameters(), lr=a.actor_lr)
    optim_q = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    modules = dict(
        actor=actor,
        critic=critic,
        target_actor=target_actor,
        target_critic=target_critic,
        optim_a=optim_a,
        optim_q=optim_q,
    )
    start_epoch = step = 0
    if a.resume:
        ck = torch.load(
            a.output / "rl_state.pth", map_location="cpu", weights_only=True
        )
        if ck["cache"] != ds.meta or ck["history"] != a.history:
            raise ValueError("Resume cache or history mismatch")
        if ck.get("initial_sha256", a.initial_sha256) != a.initial_sha256:
            raise ValueError("Resume weights provenance mismatch")
        for k, m in modules.items():
            m.load_state_dict(ck[k])
        step, start_epoch = ck["step"], ck["epoch"]
        del ck
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=a.resume)
        cfg.training.experiment.output_dir = str(a.output)
        cfg.training.experiment.initial_weights_file = str(a.initial)
        resolved = to_serializable_dict(cfg)
        resolved["training"]["optimization"]["batch_size"] = a.batch * world
        (a.output / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
        (a.output / "rl_config.json").write_text(
            json.dumps(dict(vars(a), world_size=world), default=str, indent=2)
        )
    dist.barrier()

    def model(module):
        return torch.compile(module, backend=a.backend) if a.compile else module

    def distributed(module):
        return (
            DDP(module, device_ids=[device.index], broadcast_buffers=False)
            if world > 1
            else module
        )

    policy = distributed(model(actor))
    qnet = distributed(model(critic))
    next_policy = model(target_actor)
    # GPU replay has one asynchronous producer. Walk each clip in time
    # order instead of interleaving slices for multiple DataLoader workers.
    sampler = ds.sampler(a.batch, world, rank, a.seed, 1 if a.gpu_replay else a.workers)
    if len(sampler) < a.batch:
        raise ValueError("No full batch")
    if a.gpu_replay:
        from lead.policy.transfuser.dataloader.gpu_replay import GPUReplay

        loader = GPUReplay(
            ds,
            sampler,
            a.batch,
            device,
            a.seed,
            rank,
            a.replay_batches,
            a.steps,
            a.workers,
            depth=a.replay_depth,
        )
    else:
        loader = DataLoader(
            ds,
            batch_size=a.batch,
            sampler=sampler,
            num_workers=a.workers,
            pin_memory=True,
            collate_fn=ds.collate,
            drop_last=True,
            persistent_workers=a.workers > 0,
        )
    if rank == 0:
        print(
            "Starting",
            len(ds),
            "transitions",
            world,
            "GPUs",
            a.batch,
            "per GPU",
            len(loader),
            "batches/epoch",
            flush=True,
        )

    def clip(params, limit):
        norm = torch.nn.utils.clip_grad_norm_(
            params, limit, error_if_nonfinite=not a.cuda_graphs
        )
        if a.cuda_graphs:
            torch._assert_async(torch.isfinite(norm), "Non-finite gradient norm")

    def train_step(b, update, sync_target):
        now, nxt = states(b)
        label = b["future_waypoints"]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = actor.critic_state(now)
            future = target_actor.critic_state(nxt)
            proposal = next_policy(nxt)[0]
            noise = (torch.randn_like(proposal) * a.noise).clamp(
                -a.noise_clip, a.noise_clip
            )
        with torch.no_grad():
            q_next = target_critic(future, proposal + noise)
            y = backup(
                b["reward"],
                b["terminated"],
                b["truncated"],
                q_next,
                a.gamma,
                a.beta,
                a.bootstrap_truncated,
            )
        optim_q.zero_grad(set_to_none=True)
        q = qnet(state, label)
        loss_q = F.mse_loss(q, y[:, None].expand_as(q))
        loss_q.backward()
        clip(critic.parameters(), 10.0)
        optim_q.step()

        stats = {
            "critic": loss_q.detach(),
            "target": y.mean(),
            "q": q.detach().mean(),
            "reward": b["reward"].mean(),
        }
        if update:
            optim_a.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = policy(now)
            # Backpropagate through Q to the waypoints without updating critic weights.
            critic.requires_grad_(False)
            values = lower_bound(critic(state, pred[0]), a.beta)
            objective, bc = actor_loss(pred[0], label, values, a.alpha)
            extra = actor.supervision(pred, b)
            loss_a = objective + a.aux_weight * extra
            loss_a.backward()
            critic.requires_grad_(True)
            clip(actor.planning_decoder.parameters(), 5.0)
            optim_a.step()
            polyak(target_actor, actor, a.tau)
            stats.update(
                actor=loss_a.detach(),
                bc=bc.detach(),
                lcb=values.detach().mean(),
                aux=extra.detach(),
            )
        if sync_target:
            polyak(target_critic, critic, a.tau)

        return stats

    runner = None
    if a.cuda_graphs:
        from rl_cuda_graph import GraphSteps, prepare_optimizers

        prepare_optimizers(optim_a, optim_q)
        runner = GraphSteps(train_step, rank)

    started = time.monotonic()
    for epoch in range(start_epoch, a.epochs):
        sampler.set_epoch(epoch)
        seed = a.seed + rank + epoch * world
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        for it, b in enumerate(loader, 1):
            step += 1
            b = move(b, device)
            update = step > a.warmup and step % a.delay == 0
            sync_target = step % a.delay == 0
            if runner is not None and step > a.warmup:
                stats = runner(b, update)
            else:
                stats = train_step(b, update, sync_target)
            if it == 1 or step % a.log_every == 0 or it == len(loader) or it == a.steps:
                vals = torch.stack(list(stats.values()))
                dist.all_reduce(vals)
                if rank == 0:
                    record = dict(
                        epoch=epoch + 1,
                        step=step,
                        elapsed=round(time.monotonic() - started, 2),
                        **dict(zip(stats, (vals / world).tolist(), strict=True)),
                    )
                    if runner is not None:
                        record.update(graph_replays=runner.replays)
                    if a.gpu_replay:
                        record.update(
                            replay_blocks=loader.blocks,
                            replay_wait_s=round(loader.wait, 3),
                            gpu_peak_gib=round(
                                torch.cuda.max_memory_allocated(device) / 2**30, 2
                            ),
                        )
                    print(json.dumps(record, allow_nan=False), flush=True)
                    with (a.output / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
            if a.steps and it >= a.steps:
                break
        if rank == 0:
            base.update({k: v.detach().cpu() for k, v in actor.state_dict().items()})
            atomic_save(base, a.output / f"model_{epoch + 1:04d}.pth")
            atomic_save(
                dict(
                    cache=ds.meta,
                    initial_sha256=a.initial_sha256,
                    history=a.history,
                    epoch=epoch + 1,
                    step=step,
                    **{k: m.state_dict() for k, m in modules.items()},
                ),
                a.output / "rl_state.pth",
            )
            if a.tsne:
                visualize(ds, actor, device, epoch + 1, a.output, a.seed)
            print("Saved epoch", epoch + 1, flush=True)
        dist.barrier()


if __name__ == "__main__":
    args = parse()
    # An outstanding NCCL barrier on peers can deadlock cleanup on an exception.
    # Let torchrun report that rank and terminate its peers on a failed step.
    if args.cuda_graphs:
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
    device, rank, world = setup()
    if args.cuda_graphs:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            main(args, device, rank, world)
    else:
        main(args, device, rank, world)
    dist.destroy_process_group()
