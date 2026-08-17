#!/usr/bin/env sh
# 一键启动 qwen3-asr：同步依赖后执行完整采集/转写流水线。
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$PROJECT_DIR"

./project_env.sh sync
exec ./project_env.sh run qwen3-asr
