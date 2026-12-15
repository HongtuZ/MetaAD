#!/bin/bash
# 循环运行 hf download，直到下载成功为止（hf download 支持断点续传，失败后重试会接着下载）

REPO_ID="ln2697/lead-123d"
REVISION="b9c4f6234a3e967981af8d8168f8670ee4348440"
LOCAL_DIR="/mnt/dataset/0/zhouhongtu/lead/123D"
MAX_WORKERS=8          # 降低并发下载数，减少镜像站请求压力（默认 8）
RETRY_INTERVAL=30      # 首次失败后等待的秒数
MAX_RETRY_INTERVAL=600 # 退避等待上限（秒），应对 429 限流
# 认证 token：优先使用外部环境变量 HF_TOKEN，未设置时用下面的默认值
# 注意：不建议把 token 硬编码提交到 git，推荐运行前 export HF_TOKEN=xxx
export HF_TOKEN="${HF_TOKEN:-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}"

# 禁用 Xet 下载协议：Xet 每个文件都要请求 xet-read-token API，
# 文件多时极易触发 "10000 api requests per 5 minutes" 限流；回退到普通 HTTP 下载
export HF_HUB_DISABLE_XET=1

attempt=0
wait_seconds=${RETRY_INTERVAL}
output_log=$(mktemp /tmp/hf_download_output.XXXXXX)
trap 'rm -f "${output_log}"' EXIT

while true; do
    attempt=$((attempt + 1))
    echo "=========================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 第 ${attempt} 次尝试下载..."
    echo "=========================================="

    # 输出同时打印到终端和临时日志，便于检测"假成功"
    hf download "${REPO_ID}" \
        --repo-type dataset \
        --revision "${REVISION}" \
        --local-dir "${LOCAL_DIR}" \
        --max-workers "${MAX_WORKERS}" 2>&1 | tee "${output_log}"
    exit_code=${PIPESTATUS[0]}

    # 注意：远程仓库被 429 拒绝时，snapshot_download 会直接返回已存在的本地目录
    # 并以退出码 0 结束（"Returning existing local_dir ... cannot be accessed"），
    # 此时文件并未下完，必须视为失败继续重试
    if [ "${exit_code}" -eq 0 ] && ! grep -q "Returning existing local_dir" "${output_log}"; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] 下载成功！共尝试 ${attempt} 次。"
        exit 0
    fi

    if [ "${exit_code}" -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] 检测到假成功：远程仓库不可访问（429），仅返回了本地目录，继续重试。"
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 下载失败（可能是 429 限流），${wait_seconds} 秒后重试..."
    sleep "${wait_seconds}"
    # 指数退避：每次失败等待时间翻倍，直到上限
    wait_seconds=$((wait_seconds * 2))
    if [ "${wait_seconds}" -gt "${MAX_RETRY_INTERVAL}" ]; then
        wait_seconds=${MAX_RETRY_INTERVAL}
    fi
done