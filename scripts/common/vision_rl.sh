#!/usr/bin/env bash
# Usage: bash scripts/common/vision_rl.sh build|verify|train|all
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src:$PWD/scripts/common:$PWD/outputs/local_training/tsne_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LEAD_RUNTIME_TYPE_CHECKING=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PY123D_DATA_ROOT=${PY123D_DATA_ROOT:-/mnt/dataset/0/zhouhongtu/lead/123D}
export GPU_IDS=${GPU_IDS:-0,1,2,3} BATCH_PER_GPU=256 META_HISTORY_LENGTH=32 LEAD_CPU_AFFINITY=1
export RL_INIT="$PWD/checkpoints/visiononly_resnet34_pretrain_v1.5.1/seed0/model_0030.pth"
export RL_ROOT="$PY123D_DATA_ROOT/visiononly_v151_rl"
source_cache="$PY123D_DATA_ROOT/meta_posttrain_rl_waypoints_v1"
args=(--source "$source_cache" --root "$RL_ROOT" --initial "$RL_INIT")
mode=${1:-all}
case "$mode" in
    build|verify|train|all) ;;
    *) echo "Expected build, verify, train or all"; exit 2 ;;
esac
if [[ "$mode" == build || "$mode" == all ]]; then
    IFS=, read -ra cards <<< "$GPU_IDS"
    ids=()
    for i in "${cards[@]}"; do
        ids+=("$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)")
    done
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${ids[*]}") torchrun --standalone --nproc-per-node="${#cards[@]}" scripts/common/build_vision_rl.py "${args[@]}"
    python -u scripts/common/build_vision_rl.py "${args[@]}" --finalize
fi
if [[ "$mode" != train ]]; then
    bash scripts/common/offline_rl.sh verify --workers 24
fi
if [[ "$mode" == train || "$mode" == all ]]; then
    alpha=3.5
    extra=()
    if [[ "${STABILITY_TEST:-0}" == 1 ]]; then
        alpha=2.5
        EPOCHS=${EPOCHS:-100}
        CRITIC_BC_WEIGHT=0.05
        extra=(--critic-lr 0.0001 --critic-loss huber --target-audit --noise 0.1 --noise-clip 0.3)
    fi
    saves=(--latest-only)
    if [[ -n "${SAVE_EPOCHS:-}" ]]; then
        read -ra epochs_to_save <<< "$SAVE_EPOCHS"
        saves=(--save-epochs "${epochs_to_save[@]}")
    fi
    job="$PWD/outputs/local_training/visiononly_v151_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
    mkdir "$job"
    export RUN_DIR="$job/run"
    nohup setsid bash scripts/common/offline_rl.sh train --epochs "${EPOCHS:-3000}" --critic-bc-weight "${CRITIC_BC_WEIGHT:-0}" --tsne --tsne-every 50 --bc-weight 0.5 --gamma 0.99 --alpha "$alpha" --beta 1.0 --gpu-replay --compile --backend inductor --cuda-graphs --replay-depth 0 --replay-batches 16 "${saves[@]}" "${extra[@]}" >"$job/train.log" 2>&1 </dev/null &
    echo $! > "$job/torchrun.pid"
    echo "PID $!  Log $job/train.log"
fi
