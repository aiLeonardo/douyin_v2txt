#!/usr/bin/env python3
"""Summarize a Douyin transcript with a local OpenAI-compatible chat completions server.

Talks to an oMLX-style local server (verified against http://127.0.0.1:8000/v1/chat/completions
in this project's dev setup). Not proxied: it's a loopback call to a model server on the same
machine, not network egress to a third-party site.
"""

from __future__ import annotations

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_API_KEY = "mwLgXiw"
# Skip models that aren't general-purpose chat/instruct models (e.g. this project's own
# ASR/OCR models served from the same oMLX instance) when auto-picking a default.
NON_CHAT_MODEL_HINTS = ("asr", "ocr")

CATEGORY_FOCUS = {
    "财经股市投资": "提炼具体的观点、标的/板块、点位或数据、操作建议与风险提示；如实转述原话立场，不做你自己的投资建议背书。",
    "AI科技工具": "提炼涉及的工具/模型名称、核心功能、使用方法或操作步骤、适用场景。",
    "时政新闻评论": "提炼涉及的关键事实（时间、地点、事件）与核心观点/立场，只转述视频内容，不夹带你自己的立场判断。",
    "营销创业": "提炼具体的方法论、案例、数据结果与可复用的执行步骤。",
    "医疗健康科普": "提炼医学知识点、适用人群/症状、注意事项；结尾保留“仅供参考，具体请遵医嘱”提示。",
}
DEFAULT_FOCUS = "提炼视频的核心信息与关键结论。"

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


def summarize_transcript(
    text: str,
    *,
    nickname: str,
    category: str,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    timeout: float = 120.0,
) -> str:
    focus = CATEGORY_FOCUS.get(category, DEFAULT_FOCUS)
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
