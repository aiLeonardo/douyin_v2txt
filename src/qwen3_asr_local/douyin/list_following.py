#!/usr/bin/env python3
"""List the accounts the logged-in Douyin account follows — pure HTTP, no browser required.

Ground truth (request-nodriver/douyin_self_following2.json, captured with a real headed
browser session under .claude/skills/parameter-empirical/): both `aweme/v1/web/user/profile/self/`
(resolves the logged-in account's own uid/sec_uid) and `aweme/v1/web/user/following/list/`
(paginated following list) accept the same cookie-only fallback as the post-list endpoint in
list_user_videos.py — omitting `a_bogus`/`msToken`/`verifyFp` entirely still returns
status_code=0 with real data; verified against the browser-rendered "关注 (110)" modal (same
account order, same nicknames, same total count).

Called by seed_bloggers.py to resolve the logged-in account's own following list; not a
standalone CLI.
"""

from __future__ import annotations

import time
from typing import Any, Iterator

from curl_cffi import requests as cffi_requests

SELF_PROFILE_URL = "https://www.douyin.com/aweme/v1/web/user/profile/self/"
FOLLOWING_LIST_URL = "https://www.douyin.com/aweme/v1/web/user/following/list/"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"


def fetch_self_ids(cookies: dict[str, str], *, proxy: str | None) -> tuple[str, str]:
    """Resolve the logged-in account's (user_id, sec_user_id) via the self-profile endpoint."""
    proxies = {"http": proxy, "https": proxy} if proxy else None
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.douyin.com/user/self",
    }
    query = {
        "device_platform": "webapp",
        "aid": "6383",
        "channel": "channel_pc_web",
        "version_code": "170400",
        "version_name": "17.4.0",
    }
    response = cffi_requests.get(
        SELF_PROFILE_URL, params=query, headers=headers, cookies=cookies,
        impersonate="chrome124", proxies=proxies, timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status_code") != 0:
        raise RuntimeError(f"Douyin 自身资料接口返回异常 status_code={payload.get('status_code')}: {response.text[:200]}")
    user = payload.get("user") or {}
    uid, sec_uid = user.get("uid"), user.get("sec_uid")
    if not uid or not sec_uid:
        raise RuntimeError("未能从自身资料接口解析出 uid/sec_uid，cookie 可能已失效")
    return uid, sec_uid


def iter_following(
    user_id: str,
    sec_user_id: str,
    cookies: dict[str, str],
    *,
    proxy: str | None,
    page_size: int = 20,
    request_delay: float = 1.5,
) -> Iterator[dict[str, Any]]:
    """Yield followed-account entries, paging via offset until has_more is falsy."""
    proxies = {"http": proxy, "https": proxy} if proxy else None
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.douyin.com/user/self",
    }
    offset = 0
    while True:
        query = {
            "device_platform": "webapp",
            "aid": "6383",
            "channel": "channel_pc_web",
            "user_id": user_id,
            "sec_user_id": sec_user_id,
            "offset": str(offset),
            "min_time": "0",
            "max_time": "0",
            "count": str(page_size),
            "source_type": "4",
            "gps_access": "0",
            "address_book_access": "0",
            "is_top": "1",
            "version_code": "170400",
            "version_name": "17.4.0",
        }
        response = cffi_requests.get(
            FOLLOWING_LIST_URL, params=query, headers=headers, cookies=cookies,
            impersonate="chrome124", proxies=proxies, timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status_code") != 0:
            raise RuntimeError(f"Douyin 关注列表接口返回异常 status_code={payload.get('status_code')}: {response.text[:200]}")
        followings = payload.get("followings") or []
        for user in followings:
            yield user
        if not payload.get("has_more") or not followings:
            return
        offset += page_size
        time.sleep(request_delay)
