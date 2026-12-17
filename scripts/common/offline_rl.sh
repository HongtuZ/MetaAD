#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
mode=${1:-train}
shift || true
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/scripts/common:$PWD/outputs/local_training/tsne_deps:${PYTHONPATH:-}"
export PY123D_DATA_ROOT=${PY123D_DATA_ROOT:-$(sed -n 's/^PY123D_DATA_ROOT=//p' .env)}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 LEAD_RUNTIME_TYPE_CHECKING=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
initial="${RL_INIT:-$PWD/checkpoints/resnet34_v1.5.0/seed0/model_0030.pth}"
root=${RL_ROOT:-$PY123D_DATA_ROOT/meta_posttrain_rl_waypoints_v1}
if [[ "$mode" == build ]]; then
    exec python -u scripts/common/build_rl_cache.py --cache "${POSTTRAIN_ROOT:-$PY123D_DATA_ROOT/meta_posttrain_resnet34_v150_seed0_0030_4hz16_v1}" \
    --initial "$initial" \
    --rewards "${REWARD_ROOT:-$PWD/outputs/rewards/lead_waypoints_v1}" --root "$root" --workers "${BUILD_WORKERS:-32}" "$@"
fi
[[ -s "$root/manifest.json" ]] || { echo "Missing RL manifest at $root" >&2; exit 1; }
if [[ "$mode" == verify ]]; then
    exec python -u scripts/common/verify_rl_cache.py --root "$root" "$@"
fi
[[ "$mode" == train ]] || { echo "Usage: $0 build|train|verify" >&2; exit 2; }
IFS=, read -ra cards <<< "${GPU_IDS:-0,1,2,3}"
uuids=()
for id in "${cards[@]}"; do
    uuid=$(nvidia-smi -i "$id" --query-gpu=uuid --format=csv,noheader)
    [[ -n "$uuid" && "$uuid" != *$'\n'* ]] || exit 2
    uuids+=("$uuid")
done
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${uuids[*]}")
export NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=NVL
out=${RUN_DIR:-$PWD/outputs/local_training/td3bc_$(date +%Y%m%d_%H%M%S)}
entry=(scripts/common/train_offline_rl.py)
if [[ "${LEAD_CPU_AFFINITY:-0}" == 1 ]]; then entry=(scripts/common/numa_affinity.py "${entry[@]}"); fi
echo "Training output $out"
exec torchrun --standalone --nproc-per-node="${#cards[@]}" "${entry[@]}" --initial "$initial" --root "$root" --output "$out" --batch "${BATCH_PER_GPU:-256}" --history "${META_HISTORY_LENGTH:-32}" "$@"

