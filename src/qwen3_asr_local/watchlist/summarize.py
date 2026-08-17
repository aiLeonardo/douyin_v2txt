#!/usr/bin/env python3
"""Summarize a Douyin transcript with a local OpenAI-compatible chat completions server.

Talks to an oMLX-style local server (verified against http://127.0.0.1:8000/v1/chat/completions
in this project's dev setup). Not proxied: it's a loopback call to a model server on the same
machine, not network egress to a third-party site.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import yaml

from ..config import LLM_API_KEY as DEFAULT_API_KEY
from ..config import LLM_BASE_URL as DEFAULT_BASE_URL
from ..config import PROJECT_DIR

# Skip models that aren't general-purpose chat/instruct models (e.g. this project's own
# ASR/OCR models served from the same oMLX instance) when auto-picking a default.
NON_CHAT_MODEL_HINTS = ("asr", "ocr")

DEFAULT_CATEGORY_FOCUS_FILE = PROJECT_DIR / "config" / "category_focus.yaml"

SYSTEM_PROMPT = (
    "你是一个中文短视频内容提炼助手。输入是一段抖音视频的转写文本（可能带语音识别噪音或口语化表达），"
    "请提炼成简体中文的结构化要点。只使用转写文本中出现的信息，不要编造、不要逐字复述原文。"
)


def pick_default_model(base_url: str, api_key: str, *, timeout: float = 10.0) -> str:
    """Auto-pick the first non-ASR/OCR model from /v1/models."""
    response = httpx.get(f"{base_url}/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
    response.raise_for_status()
    models = response.json().get("data") or []
    if not models:
        raise RuntimeError(f"{base_url}/v1/models 未返回任何模型")
    for model in models:
        model_id = model.get("id", "")
        if not any(hint in model_id.lower() for hint in NON_CHAT_MODEL_HINTS):
            return model_id
    return models[0]["id"]


def load_category_focus(path: Path) -> dict[str, str]:
    """Load the category -> summarization-focus map (must include a "default" key)."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def summarize_transcript(
    text: str,
    *,
    nickname: str,
    category: str,
    model: str,
    category_focus: dict[str, str],
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    timeout: float = 120.0,
) -> str:
    focus = category_focus.get(category) or category_focus["default"]
    user_prompt = (
        f"博主：{nickname}（分类：{category}）\n"
        f"提炼要求：{focus}\n"
        "输出格式：\n"
        "一句话总结：<一句话>\n"
        "要点：\n"
        "- <要点1>\n"
        "- <要点2>\n"
        "（3~6条要点；转写内容不足以支撑要点时可省略“要点”部分）\n\n"
        f"转写文本：\n{text.strip()}"
    )
    response = httpx.post(
        f"{base_url}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM 未返回结果: {payload}")
    return choices[0]["message"]["content"].strip()
