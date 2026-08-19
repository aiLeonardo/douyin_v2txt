#!/usr/bin/env sh
# 后台启动 qwen3-asr：同步依赖后在后台运行完整流水线，终端只报告启动是否成功；
# 实际进度看 logs/ 下最新的 scan_*.log。
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_DIR"

./project_env.sh sync

nohup ./project_env.sh run qwen3-asr >/dev/null 2>&1 &
pid=$!
sleep 1

if kill -0 "$pid" 2>/dev/null; then
    echo "[已启动] qwen3-asr 后台运行中，PID=$pid"
else
    echo "[启动失败] 进程未能保持运行，请查看 logs/ 下最新日志" >&2
    exit 1
fi
