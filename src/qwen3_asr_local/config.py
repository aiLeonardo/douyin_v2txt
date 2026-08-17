#!/usr/bin/env python3
"""Centralized runtime configuration — the single source for every default that used to be
duplicated per-module (proxy address, cookie path, MySQL credentials, local LLM endpoint).

Plain constants, not env-overridable: this tool only ever runs on the author's own machine, so
these are the project's actual local dev environment (loopback proxy, local MySQL, local LLM
server) — not placeholders standing in for values some other deployment would supply via env
vars. Change a value by editing it here. ASR_OCR_ENABLED is the one exception: it's a debug
toggle meant to be flipped per shell session (e.g. `export ASR_OCR_ENABLED=false` while
iterating on transcription without OCR) without editing this file, so it stays env-overridable.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

# --- Douyin ---
DOUYIN_PROXY = "http://127.0.0.1:10792"
DOUYIN_COOKIE_FILE = PROJECT_DIR / "credentials" / "douyin_cookie.json"
DOUYIN_OUTPUT_DIR = PROJECT_DIR / "videos"

# --- ASR ---
# 无字幕视频的画面烧录字幕 OCR 校正，默认开启；调试时可用 ASR_OCR_ENABLED=false 临时关闭。
ASR_OCR_ENABLED = os.environ.get("ASR_OCR_ENABLED", "true").lower() != "false"

# --- MySQL (video_digest database) ---
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "rootpass"
MYSQL_DATABASE = "video_digest"
MYSQL_CHARSET = "utf8mb4"

# --- Local LLM (oMLX OpenAI-compatible server) ---
LLM_BASE_URL = "http://127.0.0.1:8000"
LLM_API_KEY = "mwLgXiw"

# --- WeChat push (gowechat_bot's goapi — a separate project, ~/Documents/mycodes/gowechat_bot;
# that process must already be running, this repo never starts/stops it) ---
WECHAT_PUSH_URL = "http://127.0.0.1:8765/api/send"
WECHAT_ACCOUNT = "875082a497ef-im-bot"
# Must be a WeChat user who has already messaged this bot at least once (gowechat_bot needs
# an inbound message first to establish a context_token before it can push outbound).
WECHAT_TO = "o9cq809G7-lkUKZ18nCN5QSvgMyE@im.wechat"
