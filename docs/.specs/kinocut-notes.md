# Kinocut 备忘：Agent 视频剪辑

## 定位

[Kinocut](https://github.com/KyaniteLabs/kinocut) 是面向 AI Agent 的本地优先视频编辑工具：
以 MCP Server、Python 库和 `kino` CLI 形式封装 FFmpeg 操作，而不是一个传统时间线 GUI。

## 可能用途

- 将长访谈、播客或 Douyin 视频自动筛选、裁剪为 Shorts / Reels / TikTok 竖屏片段。
- 调用转录、字幕烧录、缩放、音频规范化、章节和质量检查等结构化工具。
- 让 Codex、Claude Code 等 Agent 基于转写文本制定剪辑方案，并以可复现命令执行。
- 在自动化或 CI 流程中生成可供人工审核的成片与处理记录（Video Receipts）。

## 与本项目的关系

本仓库当前负责下载与本地 Qwen3-ASR 转写，适合作为 Kinocut 的上游：先产生同名 TXT
或带时间戳的转写数据，再由 Agent 决定高光片段并调用 Kinocut 输出剪辑。当前不改变
`transcribe.py` 的 TXT-only 输出约束，也不将 Kinocut 作为现有流程的运行依赖。

## 采用前提与注意事项

- Kinocut 需要系统可用的 FFmpeg；其 MCP/CLI 工具将实际读写媒体文件。
- 它是开源项目（Apache-2.0），但属于快速迭代的 Agent 工具；接入前应在少量本地样本
  上验证字幕、中文转录衔接、剪辑质量与导出稳定性。
- 第三方项目如需下载、构建或执行，必须仅在 Docker 内运行，遵守本仓库的第三方执行规则。

## 参考

- [Kinocut README](https://github.com/KyaniteLabs/kinocut)
- [Kinocut MCP Registry](https://registry.modelcontextprotocol.io/)
