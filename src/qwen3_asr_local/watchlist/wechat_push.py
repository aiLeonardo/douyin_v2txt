#!/usr/bin/env python3
"""Push one video's full digest content to WeChat via gowechat_bot's local goapi.

Talks to `weixinbot goapi -d` (a separate project, ~/Documents/mycodes/gowechat_bot) at
config.WECHAT_PUSH_URL — that process must already be running (see its own README); this
module never starts/stops it. Verified against the real endpoint: POST returns
`{"code":0,"message":"success","data":{"messageId":"..."}}` on success.

Pushed per video, not batched — each video is its own WeChat message (or messages), sent and
marked pushed independently, so one video's failure never blocks or hides another's. WeChat
(phone) and videos/digest/<date>.md (PC) are independent surfaces — the push carries the
video's own full summary, never a pointer back to the PC-side file. When a single video's
content would exceed MAX_MESSAGE_CHARS it's split into several messages sent in sequence,
never truncated. Any failure here (goapi not running, session expired, target never messaged
the bot) is caught and printed, never raised — daily_scan.py's other stages must not fail just
because a push notification couldn't be delivered.

Recording is per-batch, not per-video: push_video()'s `already_sent` skips batches a previous
run already confirmed delivered, and its return value's first element is the new cumulative
confirmed count — so a video whose 3-message push fails on batch 2 doesn't get batch 1 resent
(and duplicated in the user's WeChat) on the next retry.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from ..config import WECHAT_ACCOUNT, WECHAT_PUSH_URL, WECHAT_TO

MAX_MESSAGE_CHARS = 2000

# 微信服务端会对同一会话的连续发送做限流：连发几条后就会返回
# `prepare failed`（ret=-2 errcode=0），且这个限流一旦触发就会连锁拖垮同一轮
# 剩余的全部推送（gowechat_bot 对此没有重试/退避）。用固定间隔把发送节流下来，
# 而不是一次性把所有消息打过去。
MESSAGE_SEND_DELAY = 20.0


def _pack_lines_into_batches(header: str, lines: list[str]) -> list[str]:
    """Greedily pack lines into as-few batches as fit under MAX_MESSAGE_CHARS, splitting only
    at line boundaries so a long summary's bullet points never get cut mid-sentence."""
    budget = MAX_MESSAGE_CHARS - len(header) - 20  # room for the "（i/n）" suffix + blank line
    chunks: list[str] = []
    for line in lines:
        if len(line) <= budget:
            chunks.append(line)
        else:
            # A single line longer than the whole per-batch budget (e.g. one LLM-generated
            # paragraph with no internal newline) can't be packed as one unit — split it into
            # budget-sized pieces so no batch ever exceeds MAX_MESSAGE_CHARS regardless.
            chunks.extend(line[i:i + budget] for i in range(0, len(line), budget))

    batches: list[list[str]] = [[]]
    length = 0
    for chunk in chunks:
        chunk_len = len(chunk) + 1
        if length + chunk_len > budget and batches[-1]:
            batches.append([])
            length = 0
        batches[-1].append(chunk)
        length += chunk_len

    total = len(batches)
    return [
        "\n".join([header + (f"（{i}/{total}）" if total > 1 else ""), ""] + batch).strip()
        for i, batch in enumerate(batches, start=1)
    ]


def build_video_message_batches(entry: dict[str, Any]) -> list[str]:
    title = (entry.get("title") or "").strip() or "(无标题)"
    header = f"[qwen3-asr-local] {entry['nickname']}"
    lines = [title, entry["video_url"], ""]
    lines.extend(entry["summary"].strip().splitlines())
    return _pack_lines_into_batches(header, lines)


def _send_message(message: str) -> bool:
    try:
        response = httpx.post(
            WECHAT_PUSH_URL,
            json={"account": WECHAT_ACCOUNT, "to": WECHAT_TO, "text": message},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != 0:
            print(f"  微信推送失败: {payload.get('message')}")
            return False
    except Exception as error:
        print(f"  微信推送失败: {error}")
        return False
    return True


def push_video(entry: dict[str, Any], *, already_sent: int = 0) -> tuple[int, int]:
    """Send one video's not-yet-confirmed WeChat message batches, skipping the leading
    `already_sent` batches a previous run already confirmed delivered. Returns (sent, total):
    `sent` is the new cumulative count of confirmed batches — equal to `total` only when every
    batch was sent successfully this call, less than that if one failed partway. `total` is
    computed here (not by a second, separate build_video_message_batches() call at the caller)
    so it can never disagree with the batches actually sent."""
    batches = build_video_message_batches(entry)
    sent = already_sent
    for message in batches[already_sent:]:
        ok = _send_message(message)
        time.sleep(MESSAGE_SEND_DELAY)
        if not ok:
            break
        sent += 1
    return sent, len(batches)
