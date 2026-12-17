#!/usr/bin/env bash
# Build cached TransFuser features or launch a separate MetaPlanning run.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
mode=${1:-build}
shift || true
export PATH="$PWD/.venv/bin:$PATH"
export PY123D_DATA_ROOT=${PY123D_DATA_ROOT:-$(sed -n 's/^PY123D_DATA_ROOT=//p' .env)}
: "${PY123D_DATA_ROOT:?Set PY123D_DATA_ROOT}"
export HF_HOME=${HF_HOME:-$(sed -n 's/^HF_HOME=//p' .env)}
export HF_HUB_OFFLINE=1 LEAD_RUNTIME_TYPE_CHECKING=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=${BEV_ROOT:-$PY123D_DATA_ROOT/frozen_bev_resnet34_v150_seed0_0030_v1}
weights=${BEV_WEIGHTS:-$PWD/checkpoints/resnet34_v1.5.0/seed0/model_0030.pth}
history_length=${META_HISTORY_LENGTH:-32}
if [[ "${RESUME:-0}" == 1 && -z "${META_HISTORY_LENGTH:-}" && -f "${RUN_DIR:-}/config.yaml" ]]; then
    history_length=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["policy"]["transfuser"]["meta_history_length"])' "$RUN_DIR/config.yaml")
fi
for override in "$@"; do
    if [[ "$override" == policy.transfuser.meta_history_length=* ]]; then
        history_length=${override#*=}
    fi
done
[[ "$history_length" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive history length" >&2; exit 2; }
cache_prefix="$PY123D_DATA_ROOT/meta_posttrain_resnet34_v150_seed0_0030_4hz"
posttrain_root=${POSTTRAIN_ROOT:-${cache_prefix}${history_length}_v1}
# Training can extend shorter cached windows. Builders always write to a separate store.
if [[ "$mode" == posttrain && -z "${POSTTRAIN_ROOT:-}" && "$history_length" -gt 16 &&
      ! -s "$posttrain_root/manifest.yaml" && -s "${cache_prefix}16_v1/manifest.yaml" ]]; then
    posttrain_root="${cache_prefix}16_v1"
fi
if [[ "$mode" == postcache ]]; then
    ids=""
elif [[ "$mode" == build ]]; then
    ids=${GPU_IDS:-3}
elif [[ "$mode" == train || "$mode" == posttrain ]]; then
    ids=${GPU_IDS:-1,2,3,7}
else
    echo "usage: $0 build|postcache|train|posttrain [overrides]" >&2
    exit 2
fi
IFS=, read -ra cards <<< "$ids"
uuids=()
for card in "${cards[@]}"; do
    uuids+=("$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)")
done
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${uuids[*]}")
stream=false
batch_size=64
initial="$root/init/model_backbone.pth"
if [[ "$mode" == posttrain ]]; then
    [[ -s "$posttrain_root/manifest.yaml" && -s "$posttrain_root/index.npz" ]] || { echo "Incomplete posttraining cache: $posttrain_root" >&2; exit 1; }
    stream=true
    batch_size=256
    initial="$posttrain_root/init/model_backbone.pth"
    [[ -s "$initial" && -s "$posttrain_root/init/config.yaml" ]] || { echo "Missing posttrain initialization" >&2; exit 1; }
    # This H100 setup previously crashed in masked efficient SDPA backward.
    export LEAD_SAFE_SDPA=${LEAD_SAFE_SDPA:-1}
    set -- "policy.transfuser.posttrain_cache=$posttrain_root" "$@"
fi
common=(
    "policy.transfuser.use_planning_decoder=true"
    "policy.transfuser.use_meta_planning_decoder=true"
    "policy.transfuser.freeze_backbone=true"
    "policy.transfuser.use_semantic=false"
    "policy.transfuser.use_depth=false"
    "training.data.read_from_cache_store=true"
    "training.data.use_sensor_perturbation=true"
    "training.data.use_color_augmentation=false"
    "training.optimization.use_mixed_precision_training=true"
    "training.experiment.visualize_training=false"
    "policy.transfuser.cache_store_dir_name=transfuser_training_cache"
    "policy.transfuser.cache_store_root=$PY123D_DATA_ROOT/transfuser_training_cache"
    "training.data.py123d_data_root=$PY123D_DATA_ROOT"
    "training.data.py123d_split=normal_view"
    "training.data.num_chunks=1"
    "training.data.chunk_index=0"
    "training.data.max_num_scenes=0"
    "policy.transfuser.meta_history_length=$history_length"
    "policy.transfuser.meta_stream_training=$stream"
    training.data.loader_in_order=true
)
if [[ "$mode" == build ]]; then
    [[ ${#cards[@]} == 1 ]] || { echo "Builder takes one GPU" >&2; exit 2; }
    exec python -u scripts/common/build_frozen_bev.py --root "$root" \
        --workers "${BUILD_WORKERS:-6}" --batch-size "${BUILD_BATCH:-32}" \
        "$@" "training.experiment.initial_weights_file=$weights" "${common[@]}"
fi
[[ "$mode" == posttrain || -s "$root/manifest.json" ]] || { echo "Cache not ready: $root" >&2; exit 1; }
if [[ "$mode" == postcache ]]; then
    exec python -u scripts/common/build_posttrain_cache.py --root "$posttrain_root" \
        --workers "${BUILD_WORKERS:-32}" "${common[@]}" "policy.transfuser.frozen_bev_cache=$root" \
        "training.experiment.initial_weights_file=$initial" "$@"
fi
export PYTHONPATH="${TSNE_DEPS:-$PWD/outputs/local_training/tsne_deps}:${PYTHONPATH:-}"
python -c 'import sklearn, threadpoolctl'
export NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=NVL WANDB_MODE=offline
out=${RUN_DIR:-$PWD/outputs/local_training/meta_bev_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$(dirname "$out")"
resume=false
if [[ "${RESUME:-0}" == 1 ]]; then
    : "${RUN_DIR:?Set RUN_DIR to an existing checkpoint directory}"
    state=$(find "$out" -maxdepth 1 -type f -name 'trainer_state_*.pth' | sort | tail -n 1)
    [[ -n "$state" && -s "$state" ]] || { echo "No trainer state in $out" >&2; exit 1; }
    suffix=${state##*/trainer_state_}
    [[ -s "$out/model_$suffix" && -s "$out/optimizer_$suffix" ]] || { echo "Incomplete checkpoint $suffix" >&2; exit 1; }
    resume=true
else
    mkdir "$out"
fi
echo "Training output: $out"
entry=(scripts/common/train_meta_tsne.py)
if [[ "${LEAD_CPU_AFFINITY:-0}" == 1 ]]; then
    entry=(scripts/common/numa_affinity.py "${entry[@]}")
fi
exec torchrun --standalone --nnodes=1 --nproc-per-node="${#cards[@]}" "${entry[@]}" \
    "${common[@]}" "policy.transfuser.frozen_bev_cache=$root" \
    "training.experiment.initial_weights_file=$initial" \
    "training.experiment.output_dir=$out" "training.experiment.wandb_run_name=$(basename "$out")" \
    "training.experiment.resume_from_last_checkpoint=$resume" training.experiment.wandb_project_name=lead_posttrain \
    training.lightning.accelerator=gpu "training.lightning.devices=${#cards[@]}" training.lightning.num_nodes=1 \
    "training.optimization.batch_size=$batch_size" training.lightning.accumulate_grad_batches=1 \
    training.optimization.use_torch_compile=true training.optimization.torch_compile_mode=max-autotune "$@"

