#!/usr/bin/env python3
"""Parallel local evaluation: one CARLA server per GPU.

Each GPU gets a private CARLA instance (world port base+3*i, streaming port
base+3*i+1, second RPC port base+3*i+2, traffic manager port tm_base+i) and
one worker thread that drains a shared queue of routes, so fast GPUs pick up
more work. Crashed routes are retried on the same server; a dead server is
restarted before the next route.

Must run as root (start_carla switches to the CARLA user via su). Example:

    .venv/bin/python scripts/common/parallel_eval.py \
        --checkpoint outputs/td3bc_500_20261218_095740/run \
        --route-dir src/lead/routes/benchmark_routes/bench2drive \
        --leaderboard bench2drive --gpus 0,1,2,3 --demo-video
"""

import argparse
import json
import logging
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from lead.common import runtime_variables
from lead.common.logging_setup import setup_logging

LOG = logging.getLogger(__name__)

PROJECT_ROOT = runtime_variables.project_root()
CLI_DIR = PROJECT_ROOT / "scripts" / "cli"
LEADERBOARD_FLAGS = {
    "standard": [],
    "bench2drive": ["--bench2drive"],
    "fail2drive": ["--fail2drive"],
}
CARLA_BOOT_TIMEOUT = 120
CARLA_BOOT_ATTEMPTS = 3
CARLA_POLL_INTERVAL = 2


def port_free(port: int) -> bool:
    """Whether a TCP port can be bound on all interfaces."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", port))
        except OSError:
            return False
    return True


def route_needs_rerun(result: Path) -> bool:
    """Whether a route still has to run, or run again after a crash.

    Same contract as scripts/slurm/evaluate_policy.py: a missing, unreadable
    or zero-score result is a crash; a nonzero route score counts as finished.
    """
    if not result.exists():
        return True
    try:
        checkpoint = json.loads(result.read_text(encoding="utf-8"))["_checkpoint"]
        records = checkpoint["records"]
    except (OSError, ValueError, KeyError):
        return True
    return not records or any(
        record["status"] != "Failed - TickRuntime"
        and (
            record["status"].startswith("Failed")
            or record["scores"]["score_route"] < 1e-11
        )
        for record in records
    )


def group_alive(pgid: int) -> bool:
    """Whether any non-zombie process still belongs to the process group."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text(encoding="utf-8")
            # Fields after the (possibly space-containing) comm in parentheses:
            # state, ppid, pgrp, ...
            fields = stat.rsplit(")", 1)[1].split()
            if fields[0] != "Z" and int(fields[2]) == pgid:
                return True
        except (OSError, IndexError, ValueError):
            continue
    return False


def carla_pgids(port: int) -> set[int]:
    """Process groups of the CARLA wrapper and engine serving <port>.

    su and the engine may leave the wrapper's process group, so the group to
    kill must be discovered from the live processes rather than assumed.
    """
    pgids: set[int] = set()
    needle = f"-world-port={port}".encode()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            cmdline = Path(f"/proc/{entry}/cmdline").read_bytes()
            if b"CarlaUE4" not in cmdline or needle not in cmdline:
                continue
            stat = Path(f"/proc/{entry}/stat").read_text(encoding="utf-8")
            pgids.add(int(stat.rsplit(")", 1)[1].split()[2]))
        except (OSError, IndexError, ValueError):
            continue
    return pgids


def engine_gpu_index(port: int, timeout: int = 90) -> int | None:
    """nvidia-smi index of the GPU the CARLA engine on <port> renders on.

    UE4's -graphicsadapter follows Vulkan enumeration order, which need not
    match the nvidia-smi order, and this driver exposes no device UUIDs to
    Vulkan. The truth is therefore read from nvidia-smi once the engine has
    allocated its GPU memory.
    """
    needle = f"-world-port={port}".encode()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pids = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                cmdline = Path(f"/proc/{entry}/cmdline").read_bytes()
            except OSError:
                continue
            if b"CarlaUE4-Linux-Shipping" in cmdline and needle in cmdline:
                pids.append(int(entry))
        if pids:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                text=True,
            )
            uuid_by_pid = {
                int(pid.strip()): uuid.strip()
                for pid, uuid in (line.split(",") for line in apps.splitlines())
            }
            gpu_uuid = uuid_by_pid.get(pids[0])
            if gpu_uuid:
                gpus = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                    text=True,
                )
                for line in gpus.splitlines():
                    index, uuid = line.split(",")
                    if uuid.strip() == gpu_uuid:
                        return int(index)
        time.sleep(CARLA_POLL_INTERVAL)
    return None


def calibrate_adapters(
    gpus: list[int], scratch_port: int, output_dir: Path
) -> dict[int, int]:
    """Map each requested physical GPU to its Vulkan adapter index.

    Boots one short-lived CARLA per not-yet-known adapter on a scratch port
    and reads the GPU it lands on from nvidia-smi. The adapter->GPU map is
    cached against the driver version and GPU UUIDs, so this runs once per
    machine/driver, not per evaluation.
    """
    cache_path = runtime_variables.output_dir_root() / ".vulkan_adapter_map.json"
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).split()
    cache_key = {"driver": driver, "gpus": uuids}
    mapping: dict[int, int] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache.get("key") == cache_key:
                mapping = {int(a): int(p) for a, p in cache["map"].items()}
        except (OSError, ValueError, KeyError):
            pass

    needed = set(gpus)
    for adapter in range(len(uuids)):
        if needed <= set(mapping.values()):
            break
        if adapter in mapping:
            continue
        LOG.info(f"Calibrating Vulkan adapter {adapter} on scratch port {scratch_port}...")
        server = CarlaServer(
            adapter, scratch_port, output_dir / "logs" / f"calibrate_adapter{adapter}.log"
        )
        server.start()
        try:
            physical = engine_gpu_index(scratch_port)
            if physical is not None:
                mapping[adapter] = physical
                LOG.info(f"Vulkan adapter {adapter} renders on GPU {physical}.")
            else:
                LOG.warning(f"Adapter {adapter}: no GPU allocation seen; skipping.")
        finally:
            server.stop()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"key": cache_key, "map": mapping}, indent=2), encoding="utf-8"
    )
    inverse = {physical: adapter for adapter, physical in mapping.items()}
    missing = needed - set(inverse)
    if missing:
        raise SystemExit(
            f"No Vulkan adapter found for GPUs {sorted(missing)}. "
            f"Delete {cache_path} and retry."
        )
    return {gpu: inverse[gpu] for gpu in gpus}


def gpu_cpu_map(gpus: list[int]) -> dict[int, list[int]]:
    """Disjoint CPU sets per GPU, taken from the GPU's local NUMA node.

    Workers sharing a NUMA node split its CPUs evenly so no two workers ever
    compete for the same core.
    """
    allowed = os.sched_getaffinity(0)
    buses = {}
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    for line in query.splitlines():
        index, bus = line.split(",")
        # nvidia-smi prints an 8-digit domain; sysfs uses the 4-digit form.
        buses[int(index)] = bus.strip()[-12:].lower()
    node_cpus: dict[int, list[int]] = {}
    gpu_node: dict[int, int] = {}
    for gpu in gpus:
        cpulist = Path(f"/sys/bus/pci/devices/{buses[gpu]}/local_cpulist").read_text().strip()
        cpus: set[int] = set()
        for part in cpulist.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                cpus.update(range(int(lo), int(hi) + 1))
            else:
                cpus.add(int(part))
        cpus &= allowed
        node = int(Path(f"/sys/bus/pci/devices/{buses[gpu]}/numa_node").read_text().strip())
        gpu_node[gpu] = node
        node_cpus.setdefault(node, sorted(cpus))
    sharing: dict[int, int] = {}
    for gpu in gpus:
        sharing[gpu_node[gpu]] = sharing.get(gpu_node[gpu], 0) + 1
    seen: dict[int, int] = {}
    cpu_map = {}
    for gpu in gpus:
        node = gpu_node[gpu]
        cpus = node_cpus[node]
        count = sharing[node]
        if count == 1:
            cpu_map[gpu] = cpus
        else:
            rank = seen.get(node, 0)
            seen[node] = rank + 1
            cpu_map[gpu] = cpus[rank * len(cpus) // count : (rank + 1) * len(cpus) // count]
        LOG.info(f"[GPU {gpu}] bound to NUMA node {node}, CPUs {cpu_map[gpu]}")
    return cpu_map


def taskset_prefix(cpus: list[int] | None) -> list[str]:
    """taskset execs its target, so the wrapper pid and process group stay put."""
    if not cpus:
        return []
    return ["taskset", "-c", ",".join(str(cpu) for cpu in cpus)]


class CarlaServer:
    """One CARLA instance pinned to a GPU, owned by a worker thread."""

    def __init__(
        self, gpu: int, port: int, log_path: Path, cpus: list[int] | None = None
    ) -> None:
        self.gpu = gpu
        self.port = port
        self.log_path = log_path
        self.cpus = cpus
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        """Launch start_carla in its own session so the whole tree can be killed."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(self.log_path, "ab")
        self.process = subprocess.Popen(
            [
                *taskset_prefix(self.cpus),
                str(CLI_DIR / "start_carla"),
                str(self.port),
                str(self.gpu),
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_file.close()

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def wait_ready(self, timeout: int = CARLA_BOOT_TIMEOUT) -> bool:
        """Wait until the engine ticks and serves a map, or dies trying."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive():
                return False
            probe = subprocess.run(
                [sys.executable, str(CLI_DIR / "test_carla_connection"), str(self.port)],
                capture_output=True,
                check=False,
            )
            if probe.returncode == 0:
                return True
            time.sleep(CARLA_POLL_INTERVAL)
        return False

    def stop(self) -> None:
        """Kill the whole CARLA process tree: su, CarlaUE4.sh and the engine.

        The engine ignores SIGTERM and may sit in a different process group
        than the wrapper, so escalate to SIGKILL based on the groups actually
        found for this server's port.
        """
        if self.process is None:
            return
        groups = {self.process.pid} | carla_pgids(self.port)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pgid in groups:
                try:
                    os.killpg(pgid, sig)
                except ProcessLookupError:
                    pass
            try:
                self.process.wait(timeout=1)  # reap the wrapper zombie
            except subprocess.TimeoutExpired:
                pass
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if not any(group_alive(pgid) for pgid in groups):
                    return
                time.sleep(0.5)
        LOG.warning(f"CARLA process groups {groups} survived SIGKILL.")


def evaluate_route(
    route_file: Path,
    args: argparse.Namespace,
    gpu: int,
    port: int,
    tm_port: int,
    route_output_dir: Path,
    log_path: Path,
    stop_event: threading.Event,
    cpus: list[int] | None = None,
) -> int:
    """Run python -m lead for one route; return its exit code."""
    cmd = [
        *taskset_prefix(cpus),
        sys.executable,
        "-m",
        "lead",
        "--checkpoint",
        str(Path(args.checkpoint).absolute()),
        "--routes",
        str(route_file.absolute()),
        *LEADERBOARD_FLAGS[args.leaderboard],
        "--port",
        str(port),
        "--traffic-manager-port",
        str(tm_port),
        "--gpu",
        str(gpu),
        "--timeout",
        str(args.route_timeout),
        "--output-dir",
        str(route_output_dir),
    ]
    env = os.environ.copy()
    # Match CUDA device order to nvidia-smi so --gpu selects the physical card.
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # One inference process per GPU: without this each ranks up threads for all
    # host cores and the workers starve each other (GPUs idle, load in the
    # hundreds). Same single-thread convention as the other scripts; callers
    # may override individual pools (e.g. NUMBA_NUM_THREADS=8 for the parallel
    # RANSAC ground-removal kernel) by exporting them before launch.
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env[var] = os.environ.get(var) or "1"
    # timm pulls the pretrained backbone from HuggingFace; use the CN mirror
    # and plain HTTP (the mirror rate-limits the xet transfer protocol).
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env["PYTHONUNBUFFERED"] = "1"
    if args.demo_video:
        env["LEAD_CONFIG"] = "evaluation.produce_demo_video=true"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log_file:
        process = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while process.poll() is None:
            if stop_event.is_set():
                # Let the leaderboard clean up sensors before it exits.
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                break
            time.sleep(CARLA_POLL_INTERVAL)
        return process.returncode or 0


def boot_with_retry(server: CarlaServer, gpu: int, attempts: int = CARLA_BOOT_ATTEMPTS) -> bool:
    """Boot the engine, retrying transient startup crashes (RenderThread hangs)."""
    for attempt in range(1, attempts + 1):
        server.start()
        if server.wait_ready():
            return True
        LOG.warning(
            f"[GPU {gpu}] CARLA boot attempt {attempt}/{attempts} failed on port {server.port}."
        )
        server.stop()
    return False


def worker(
    gpu: int,
    adapter: int,
    port: int,
    tm_port: int,
    tasks: queue.Queue,
    args: argparse.Namespace,
    output_dir: Path,
    results: dict,
    results_lock: threading.Lock,
    stop_event: threading.Event,
    cpus: list[int] | None = None,
) -> None:
    """Own one CARLA server and evaluate routes until the queue is empty."""
    server = CarlaServer(adapter, port, output_dir / "logs" / f"carla_gpu{gpu}.log", cpus)
    try:
        if not boot_with_retry(server, gpu):
            LOG.error(f"[GPU {gpu}] CARLA did not come up on port {port}; worker exits.")
            return
        actual = engine_gpu_index(port, timeout=30)
        if actual != gpu:
            LOG.error(
                f"[GPU {gpu}] CARLA (adapter {adapter}) renders on GPU {actual}; "
                "adapter map is stale. Delete .vulkan_adapter_map.json and retry."
            )
            return
        LOG.info(f"[GPU {gpu}] CARLA ready on port {port} (TM {tm_port}).")

        while not stop_event.is_set():
            try:
                route_file = tasks.get_nowait()
            except queue.Empty:
                break
            route_id = route_file.stem
            route_output_dir = output_dir / "routes" / route_id
            result = route_output_dir / "checkpoint_endpoint.json"
            success = False
            for attempt in range(1, args.max_attempts + 1):
                if stop_event.is_set():
                    break
                if not server.alive():
                    LOG.warning(f"[GPU {gpu}] CARLA died; restarting before {route_id}.")
                    server.stop()
                    server = CarlaServer(
                        adapter, port, output_dir / "logs" / f"carla_gpu{gpu}.log", cpus
                    )
                    if not boot_with_retry(server, gpu):
                        LOG.error(f"[GPU {gpu}] CARLA restart failed; worker exits.")
                        return
                LOG.info(f"[GPU {gpu}] {route_id} attempt {attempt}/{args.max_attempts}.")
                evaluate_route(
                    route_file,
                    args,
                    gpu,
                    port,
                    tm_port,
                    route_output_dir,
                    output_dir / "logs" / f"{route_id}.log",
                    stop_event,
                    cpus,
                )
                if not route_needs_rerun(result):
                    success = True
                    break
                LOG.warning(f"[GPU {gpu}] {route_id} crashed; retrying.")
            with results_lock:
                results[route_id] = {"gpu": gpu, "finished": success}
            LOG.info(f"[GPU {gpu}] {route_id} {'finished' if success else 'GAVE UP'}.")
    finally:
        server.stop()


def summarize(output_dir: Path, results: dict) -> None:
    """Write summary.json and log the per-route and mean scores."""
    rows = []
    for route_id, info in sorted(results.items()):
        result = output_dir / "routes" / route_id / "checkpoint_endpoint.json"
        score = None
        try:
            checkpoint = json.loads(result.read_text(encoding="utf-8"))["_checkpoint"]
            score = checkpoint["global_record"]["scores_mean"]["score_composed"]
        except (OSError, ValueError, KeyError):
            pass
        rows.append({"route": route_id, "score_composed": score, **info})
    (output_dir / "summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    scored = [row["score_composed"] for row in rows if row["score_composed"] is not None]
    LOG.info("=" * 60)
    for row in rows:
        score = row["score_composed"]
        shown = f"{score:.2f}" if score is not None else "CRASHED"
        LOG.info(f"  {row['route']:>12}  GPU {row['gpu']}  {shown}")
    if scored:
        LOG.info(f"Mean score_composed over {len(scored)} routes: {sum(scored) / len(scored):.2f}")
    LOG.info(f"Summary written to {output_dir / 'summary.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory holding config.yaml and the model weights.",
    )
    routes = parser.add_mutually_exclusive_group(required=True)
    routes.add_argument(
        "--route-dir",
        type=Path,
        help="Directory of route XML files, one evaluation per file.",
    )
    routes.add_argument(
        "--routes",
        type=Path,
        nargs="+",
        help="Explicit route XML files.",
    )
    parser.add_argument(
        "--leaderboard",
        choices=sorted(LEADERBOARD_FLAGS),
        default="bench2drive",
        help="Leaderboard the routes belong to.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated physical GPU ids (nvidia-smi order), one CARLA "
        "server each; defaults to all GPUs. The Vulkan adapter order is "
        "calibrated automatically and cached.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to <LEAD_OUTPUT_DIR_ROOT>/parallel_evaluation/<route dir>.",
    )
    parser.add_argument("--base-port", type=int, default=2000, help="First CARLA world port.")
    parser.add_argument("--tm-base-port", type=int, default=8000, help="First traffic manager port.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Runs per route before giving up on it.",
    )
    parser.add_argument(
        "--route-timeout",
        type=float,
        default=180.0,
        help="Leaderboard timeout in seconds passed to each evaluation.",
    )
    parser.add_argument(
        "--demo-video",
        action="store_true",
        help="Export the demo video for every route.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Re-evaluate routes that already have a good result.",
    )
    parser.add_argument(
        "--bind-cpus",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pin each worker's CARLA and inference to its GPU's NUMA-local "
        "CPUs (disjoint across workers); --no-bind-cpus to disable.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    if os.geteuid() != 0:
        raise SystemExit("parallel_eval must run as root: start_carla uses su.")

    if args.gpus:
        gpus = [int(g) for g in args.gpus.split(",")]
    else:
        query = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
        )
        gpus = [int(line) for line in query.split()]
    if not gpus:
        raise SystemExit("No GPUs available.")

    route_files = (
        sorted(args.route_dir.glob("**/*.xml"))
        if args.route_dir
        else sorted(args.routes)
    )
    if not route_files:
        raise SystemExit("No route XMLs given.")
    output_dir = (
        args.output_dir
        or runtime_variables.output_dir_root()
        / "parallel_evaluation"
        / (args.route_dir.name if args.route_dir else "routes")
    ).absolute()

    tasks: queue.Queue = queue.Queue()
    skipped = 0
    for route_file in route_files:
        result = output_dir / "routes" / route_file.stem / "checkpoint_endpoint.json"
        if not args.rerun and not route_needs_rerun(result):
            skipped += 1
            continue
        tasks.put(route_file)
    LOG.info(
        f"{tasks.qsize()}/{len(route_files)} routes to evaluate on GPUs {gpus} "
        f"({skipped} skipped). Results in {output_dir}."
    )
    if tasks.empty():
        summarize(output_dir, {})
        return

    # One CARLA per GPU. CARLA binds three ports: world, streaming (world+1)
    # and a second RPC (world+2), so instances must be spaced by at least 3.
    for i, gpu in enumerate(gpus):
        port = args.base_port + 3 * i
        for candidate in (port, port + 1, port + 2, args.tm_base_port + i):
            if not port_free(candidate):
                raise SystemExit(
                    f"Port {candidate} (GPU {gpu}) is already in use. "
                    "Stop the old server or pick another --base-port."
                )
    scratch_port = args.base_port + 3 * len(gpus)
    for candidate in (scratch_port, scratch_port + 1, scratch_port + 2):
        if not port_free(candidate):
            raise SystemExit(f"Calibration scratch port {candidate} is in use.")
    adapters = calibrate_adapters(gpus, scratch_port, output_dir)
    cpu_map = gpu_cpu_map(gpus) if args.bind_cpus else {}

    results: dict = {}
    results_lock = threading.Lock()
    stop_event = threading.Event()
    threads = []
    for i, gpu in enumerate(gpus):
        thread = threading.Thread(
            target=worker,
            args=(
                gpu,
                adapters[gpu],
                args.base_port + 3 * i,
                args.tm_base_port + i,
                tasks,
                args,
                output_dir,
                results,
                results_lock,
                stop_event,
                cpu_map.get(gpu),
            ),
            name=f"gpu{gpu}",
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    try:
        while any(thread.is_alive() for thread in threads):
            time.sleep(CARLA_POLL_INTERVAL)
    except KeyboardInterrupt:
        LOG.warning("Interrupted; stopping workers and CARLA servers...")
        stop_event.set()
        for thread in threads:
            thread.join(timeout=120)

    summarize(output_dir, results)
    failed = [route_id for route_id, info in results.items() if not info["finished"]]
    if failed:
        LOG.warning(f"Routes without a good result: {', '.join(sorted(failed))}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()