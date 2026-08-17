#!/usr/bin/env bash
# Dev-only reset for the daily_scan.py watchlist pipeline.
#
# ⚠️ MANUAL, HUMAN-RUN TOOL ONLY. An AI agent must never invoke this script on its own —
# it wipes real accumulated progress (the whole discovered/transcribed/summarized backlog),
# not disposable test fixtures like gocrawl's scripts/yamibo.sh (which resets an isolated
# test-only site). Run it yourself, deliberately, when you actually want a clean slate.
#
# Stops any running daily_scan.py / mlx-vlm-server process, moves every local file the
# pipeline produced (transcripts, summaries, digests, the retired watchlist.sqlite3) into a
# timestamped .trash/ folder instead of deleting outright, then truncates video_digest's
# `videos` and `bloggers` tables. Re-seed the watchlist afterward with seed_bloggers.py.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
TRASH_DIR="$ROOT_DIR/.trash/daily_scan_${TIMESTAMP}"

echo "[1/4] 停止 daily_scan.py / mlx-vlm-server 进程（如果存在）..."
pkill -f "daily_scan\.py" 2>/dev/null && echo "  已停止 daily_scan.py" || echo "  未发现运行中的 daily_scan.py"
pkill -f "mlx_vlm\.server" 2>/dev/null && echo "  已停止 mlx-vlm-server" || echo "  未发现运行中的 mlx-vlm-server"

echo "[2/4] 从 MySQL 导出本次要清理的文件清单..."
mkdir -p "$TRASH_DIR"
FILELIST="$TRASH_DIR/_files.txt"
./project_env.sh run python3 scripts/_list_daily_scan_files.py > "$FILELIST"
echo "  候选文件 $(wc -l < "$FILELIST" | tr -d ' ') 个"

echo "[3/4] 移动本地文件到回收目录（不直接删除）..."
moved=0
while IFS= read -r rel_path; do
  [ -z "$rel_path" ] && continue
  src="$ROOT_DIR/$rel_path"
  if [ -f "$src" ]; then
    dest="$TRASH_DIR/$rel_path"
    mkdir -p "$(dirname "$dest")"
    mv "$src" "$dest"
    moved=$((moved + 1))
  fi
done < "$FILELIST"
[ -d "$ROOT_DIR/videos/digest" ] && mv "$ROOT_DIR/videos/digest" "$TRASH_DIR/digest"
[ -f "$ROOT_DIR/videos/watchlist.sqlite3" ] && mv "$ROOT_DIR/videos/watchlist.sqlite3" "$TRASH_DIR/watchlist.sqlite3"
echo "  已移动 $moved 个文件 → $TRASH_DIR"

echo "[4/4] 清空 MySQL video_digest 库（videos / bloggers 两张表）..."
./project_env.sh run python3 scripts/_truncate_daily_scan_db.py

echo
echo "daily_scan 状态已重置。重新接入监控名单请运行: uv run seed_bloggers.py"
