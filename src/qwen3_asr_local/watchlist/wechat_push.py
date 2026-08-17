#!/usr/bin/env python3
"""Push a brief daily-digest message to WeChat via gowechat_bot's local goapi.

Talks to `weixinbot goapi -d` (a separate project, ~/Documents/mycodes/gowechat_bot) at
config.WECHAT_PUSH_URL — that process must already be running (see its own README); this
module never starts/stops it. Verified against the real endpoint: POST returns
`{"code":0,"message":"success","data":{"messageId":"..."}}` on success.

The message is deliberately brief (just each video's "一句话总结" line, not the full
bullet points) — the full digest stays in videos/digest/<date>.md, this is a notification
on top of it, not a duplicate of it. Any failure here (goapi not running, session expired,
target never messaged the bot) is caught and printed, never raised — daily_scan.py's other
stages must not fail just because the push notification couldn't be delivered.
"""

from __future__ import annotations

from typing import Any

import httpx

from ..config import WECHAT_ACCOUNT, WECHAT_PUSH_URL, WECHAT_TO

MAX_MESSAGE_CHARS = 2000


def _first_line_summary(summary: str) -> str:
    """Pull just the "一句话总结：..." line out of a summarize.py summary, falling back to
    the summary's own first line when the expected template line isn't there."""
    for line in summary.splitlines():
        line = line.strip()
        if line.startswith("一句话总结"):
            return line.split("：", 1)[-1].split(":", 1)[-1].strip()
    stripped = summary.strip()
    return stripped.splitlines()[0] if stripped else ""


def build_brief_message(entries: list[dict[str, Any]], digest_path: str) -> str:
    """digest_path must already be project-relative (daily_scan.to_stored_path()) — the pushed
    message must never leak this machine's absolute filesystem layout."""
    by_category: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_category.setdefault(entry["category"], []).append(entry)

    lines = [f"[qwen3-asr-local] 关注博主更新（共 {len(entries)} 条）", ""]
    for category, items in sorted(by_category.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"【{category}】({len(items)})")
        for item in items:
            gist = _first_line_summary(item["summary"])
            lines.append(f"- {item['nickname']}：{gist}")
        lines.append("")
    lines.append(f"完整详情见 {digest_path}")
    message = "\n".join(lines).strip()
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[:MAX_MESSAGE_CHARS].rstrip() + f"\n…（内容过长已截断，完整详情见 {digest_path}）"
    return message


def push_digest(entries: list[dict[str, Any]], digest_path: str) -> bool:
    """Push a brief summary to WeChat. Returns True on confirmed delivery."""
    if not entries:
        return False
    message = build_brief_message(entries, digest_path)
    try:
        response = httpx.post(
            WECHAT_PUSH_URL,
            json={"account": WECHAT_ACCOUNT, "to": WECHAT_TO, "text": message},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as error:
        print(f"  微信推送失败: {error}")
        return False
    if payload.get("code") != 0:
        print(f"  微信推送失败: {payload.get('message')}")
        return False
    return True
