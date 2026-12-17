"""Bind each torchrun rank before Python imports the trainer and starts workers."""

import os
import subprocess
import sys
from pathlib import Path


def gpu_nodes():
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    devices = {}
    for row in inventory.splitlines():
        uuid, bus = map(str.strip, row.split(","))
        devices[uuid] = Path("/sys/bus/pci/devices", bus[-12:].lower(), "numa_node")
    # frozen_bev.sh orders full GPU UUIDs by the requested physical indices.
    return [
        int(devices[uuid].read_text())
        for uuid in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    ]


def rank_cpus(nodes, rank, allowed, *, prefer_rank_zero=False):
    node = nodes[rank]
    peers = [i for i, n in enumerate(nodes) if n == node]
    local = Path(f"/sys/devices/system/node/node{node}")
    cores = {}
    for cpu in sorted(allowed):
        path = local / f"cpu{cpu}"
        if path.is_dir():
            siblings = (path / "topology/thread_siblings_list").read_text().strip()
            cores.setdefault(siblings, []).append(cpu)
    if len(cores) < len(peers):
        raise RuntimeError(
            f"NUMA node {node} has {len(cores)} available cores for {len(peers)} ranks"
        )
    # Keep all available SMT siblings of one core on the same rank.
    index = peers.index(rank)
    if prefer_rank_zero and peers[0] == 0 and len(cores) % len(peers):
        # Give rank zero the leftover cores for its loader and logging callbacks.
        size = len(cores) // len(peers)
        start = (index - 1 if index else len(peers) - 1) * size
        end = start + size if index else len(cores)
    else:
        start = len(cores) * index // len(peers)
        end = len(cores) * (index + 1) // len(peers)
    return {cpu for core in list(cores.values())[start:end] for cpu in core}


def main():
    rank = int(os.environ["LOCAL_RANK"])
    nodes = gpu_nodes()
    if len(nodes) != int(os.environ["LOCAL_WORLD_SIZE"]) or min(nodes) < 0:
        raise RuntimeError(f"Invalid GPU NUMA topology for this torchrun job: {nodes}")
    cpus = rank_cpus(
        nodes,
        rank,
        os.sched_getaffinity(0),
        prefer_rank_zero=os.environ.get("LEAD_PREFER_RANK_ZERO") == "1",
    )
    os.sched_setaffinity(0, cpus)
    print(f"[affinity] rank={rank} numa={nodes[rank]} cpus={sorted(cpus)}", flush=True)
    os.execv(sys.executable, [sys.executable, "-u", *sys.argv[1:]])


if __name__ == "__main__":
    main()
