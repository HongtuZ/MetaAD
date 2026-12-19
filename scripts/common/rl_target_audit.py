"""Summarize all ranks and all steps, not just the minibatches printed to stdout."""

import json

import numpy as np
import torch
import torch.distributed as dist


def summarize(values, anchors, ds, epoch):
    y, q, reward, penalty, view = values.T
    if not np.isfinite(values).all():
        raise ValueError("Non-finite TD diagnostic")
    abs_y = np.abs(y)
    result = dict(
        epoch=epoch,
        samples=len(y),
        target_min=float(y.min()),
        target_max=float(y.max()),
        abs_over_30=int((abs_y > 30).sum()),
    )
    for label, data in [("target", y), ("abs_target", abs_y)]:
        for p, v in zip(
            (1, 5, 50, 95, 99, 99.9),
            np.percentile(data, [1, 5, 50, 95, 99, 99.9]),
            strict=True,
        ):
            result[f"{label}_p{p}"] = float(v)
    idx = np.argsort(abs_y)[-20:][::-1]
    result["extremes"] = [
        dict(
            route=ds.names[int(ds.logs[anchors[i]])],
            timestamp_us=int(ds.times[anchors[i]]),
            view=ds.meta["views"][int(view[i])],
            target=float(y[i]),
            q=float(q[i]),
            reward=float(reward[i]),
            penalty=float(penalty[i]),
        )
        for i in idx
    ]
    return result


def write_audit(rows, loader, epoch, path):
    local = rows.flatten(0, 1).contiguous()
    ids = loader.epoch_ids[: len(rows)].ravel()
    anchors = torch.as_tensor(loader.ds.ids[ids], device=local.device)
    world = dist.get_world_size()
    data = torch.empty((world * len(local), local.shape[1]), device=local.device)
    indices = torch.empty(world * len(local), dtype=torch.int64, device=local.device)
    dist.all_gather_into_tensor(data, local)
    dist.all_gather_into_tensor(indices, anchors)
    if dist.get_rank() == 0:
        record = summarize(data.cpu().numpy(), indices.cpu().numpy(), loader.ds, epoch)
        with path.open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
