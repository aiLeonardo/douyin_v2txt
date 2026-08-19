#!/usr/bin/env sh
# 强制关闭 start.sh 启动的后台 qwen3-asr 进程，以及它按需派生的常驻
# mlx-vlm-server 子进程（subtitle_ocr.py 的 OCR 阶段会 Popen 一个，设计上
# 跨批次复用，不会随主进程退出自动终止）。ffmpeg 是 subprocess.run() 同步
# 调用，单窗口任务很短，主进程死后它跑完即自行退出，不需要额外处理。
#
# 流水线是幂等设计（见 daily_scan.py 顶部注释），强杀后直接重新 ./start.sh
# 即可从正确断点续跑，不需要额外清理。

set -eu

# "/qwen3-asr( |$)" 精确匹配裸命令 qwen3-asr（后面接空格或到此结尾），不会
# 误杀 qwen3-asr-download 等其它独立命令；与 scripts/reset_daily_scan.sh 用
# 的是同一条已验证过的匹配模式。
pkill -9 -f '/qwen3-asr( |$)' 2>/dev/null && echo "[已关闭] qwen3-asr" || echo "未发现运行中的 qwen3-asr"
pkill -9 -f "mlx_vlm\.server" 2>/dev/null && echo "[已关闭] mlx-vlm-server" || echo "未发现运行中的 mlx-vlm-server"
