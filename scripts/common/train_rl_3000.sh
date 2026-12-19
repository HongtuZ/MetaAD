#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export GPU_IDS=${GPU_IDS:-0,1,2,3} BATCH_PER_GPU=256 META_HISTORY_LENGTH=32 LEAD_CPU_AFFINITY=1
export RL_INIT="$PWD/checkpoints/resnet34_v1.5.0/seed0/model_0030.pth"
export RL_ROOT=/mnt/dataset/0/zhouhongtu/lead/123D/meta_posttrain_rl_waypoints_v1
export NUMEXPR_NUM_THREADS=1
job="$PWD/outputs/local_training/td3bc_3000_q35_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
mkdir "$job"
export RUN_DIR="$job/run"
nohup setsid bash scripts/common/offline_rl.sh train --epochs 3000 --tsne --tsne-every 50 --bc-weight 0.5 --gamma 0.99 --alpha 3.5 --beta 1.0 --gpu-replay --compile --backend inductor --cuda-graphs --replay-depth 0 --replay-batches 16 --latest-only >"$job/train.log" 2>&1 </dev/null &
echo $! > "$job/torchrun.pid"
echo "PID $!  Log $job/train.log"
