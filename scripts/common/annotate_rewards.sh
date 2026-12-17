#!/usr/bin/env bash
# Run from the LEAD checkout. See scripts/common/reward_arrow/README.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
rr="$PWD/scripts/common/reward_arrow"
py="${PYTHON:-$PWD/.venv/bin/python}"
data="${PY123D_DATA_ROOT:-}"
if [[ -z "$data" && -f .env ]]; then
    data=$(sed -n 's/^PY123D_DATA_ROOT=//p' .env | head -1)
fi
data="${data:-$PWD/123D}"
cache="${POSTTRAIN_ROOT:-$data/meta_posttrain_resnet34_v150_seed0_0030_4hz16_v1}"
maps="${REWARD_MAPS:-$PWD/outputs/reward_inputs/npz-maps}"
out="${REWARD_ROOT:-$PWD/outputs/rewards/lead_waypoints_v1}"
export PYTHONPATH="$rr:$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LEAD_RUNTIME_TYPE_CHECKING=false
common=(--cache "$cache" --output "$out")
stage=${1:-all}
case "$stage" in
    all|raw|actions|align|verify) ;;
    *) echo "Usage: $0 [all|raw|actions|align|verify]" >&2; exit 2 ;;
esac
if [[ $stage == all || $stage == raw ]]; then
    options=()
    if [[ -n ${REWARD_WEIGHTS:-} ]]; then options+=(--weights "$REWARD_WEIGHTS"); fi
    "$py" -u "$rr/annotate.py" "${common[@]}" --data "$data" --maps "$maps" --workers "${REWARD_WORKERS:-16}" "${options[@]}"
fi
if [[ $stage == all || $stage == actions ]]; then
    "$py" -u "$rr/actions.py" "${common[@]}" --workers "${ACTION_WORKERS:-12}"
fi
if [[ $stage == all || $stage == align ]]; then
    "$py" -u "$rr/align.py" "${common[@]}"
fi

if [[ $stage == all || $stage == verify ]]; then
    "$py" -u "$rr/verify.py" "${common[@]}"
fi
