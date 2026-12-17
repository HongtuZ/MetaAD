"""Optional CUDA graphs for fixed-shape TD3+BC training, one graph per update kind."""

import torch
import torch.distributed as dist


def prepare_optimizers(*optimizers):
    # Optimizer load_state_dict restores the flags belonging to the old run.
    for opt in optimizers:
        for group in opt.param_groups:
            group.update(capturable=True, fused=True, foreach=False)
            for p in group["params"]:
                state = opt.state.get(p)
                if state and "step" in state:
                    state["step"] = state["step"].to(
                        device=p.device, dtype=torch.float32
                    )


class GraphSteps:
    def __init__(self, train_step, rank):
        self.train_step = train_step
        self.rank = rank
        self.warmed = 0
        self.inputs = {}
        self.graphs = {}
        self.replays = 0

    def __call__(self, batch, update):
        # Real updates, never dummy optimizer steps. Warm up both DDP reducers.
        if self.warmed < 12:
            stats = self.train_step(batch, update, update)
            self.warmed += int(update)
            return stats
        if not self.inputs:
            self.inputs = {k: torch.empty_like(v) for k, v in batch.items()}
        for k, dst in self.inputs.items():
            v = batch[k]
            if dst.shape != v.shape or dst.dtype != v.dtype:
                raise ValueError(f"Unexpected graph input {k}")
            dst.copy_(v, non_blocking=True)
        if update not in self.graphs:
            if dist.is_initialized():
                dist.barrier()
            stream = torch.cuda.current_stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=stream, capture_error_mode="thread_local"
            ):
                stats = self.train_step(self.inputs, update, update)
            self.graphs[update] = (graph, stats)
            if self.rank == 0:
                print(
                    "CUDA graph captured",
                    "actor+critic" if update else "critic",
                    flush=True,
                )
        graph, stats = self.graphs[update]
        graph.replay()
        self.replays += 1
        return stats
