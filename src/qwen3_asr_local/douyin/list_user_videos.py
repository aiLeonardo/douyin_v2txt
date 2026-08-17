#!/usr/bin/env python3
"""List a Douyin creator's videos via the pure-HTTP aweme/post API — no browser required.

Ground truth (see request-nodriver/douyin_user_probe7.json, captured with a real headed
browser session under .claude/skills/parameter-empirical/): the user-post-list endpoint's
`a_bogus` / `x-secsdk-web-signature` request-signing parameters are only enforced when
present-but-invalid (replaying a captured signature outside its original request gets
403 "Blocked by ArgusSecurityPlugin Sign Invalid"). Omitting both entirely lets the
server fall back to cookie-only validation, verified stable across repeated calls and
pagination. This mirrors yt-dlp's own DouyinIE, which calls the unsigned detail endpoint
and simply requires "fresh" (not necessarily logged-in) cookies.

The user-post-list endpoint mixes videos with photo-gallery posts ("图集"); gallery
entries (identified by a non-empty `images` field, aweme_type 68) have no playable video
and are filtered out here — the detail endpoint returns aweme_detail=null with
filter_reason="images_base" for them, which yt-dlp's DouyinIE otherwise surfaces as a
misleading "Fresh cookies are needed" error.

Called by daily_scan.py's discover_new_videos() to page a watched blogger's videos; not a
standalone CLI.
"""

from __future__ import annotations

import time
from typing import Any, Iterator
from urllib.parse import urlsplit

from curl_cffi import requests as cffi_requests

API_URL = "https://www.douyin.com/aweme/v1/web/aweme/post/"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"


def extract_sec_user_id(user: str) -> str:
    if "douyin.com" not in user:
        return user
    path = urlsplit(user).path
    return path.rstrip("/").rsplit("/", 1)[-1]


def iter_user_videos(
    sec_user_id: str,
    cookies: dict[str, str],
    *,
    proxy: str | None,
    page_size: int = 18,
    request_delay: float = 1.5,
) -> Iterator[dict[str, Any]]:
    """Yield aweme entries for a user, paging via max_cursor until has_more is falsy."""
    proxies = {"http": proxy, "https": proxy} if proxy else None
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Referer": f"https://www.douyin.com/user/{sec_user_id}",
    }
    max_cursor = 0
    while True:
        query = {
            "device_platform": "webapp",
            "aid": "6383",
            "channel": "channel_pc_web",
            "sec_user_id": sec_user_id,
            "max_cursor": str(max_cursor),
            "count": str(page_size),
            "publish_video_strategy_type": "2",
            "from_user_page": "1",
            "version_code": "290100",
            "version_name": "29.1.0",
        }
        response = cffi_requests.get(
            API_URL, params=query, headers=headers, cookies=cookies,
            impersonate="chrome124", proxies=proxies, timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status_code") != 0:
            raise RuntimeError(f"Douyin API 返回异常 status_code={payload.get('status_code')}: {response.text[:200]}")
        aweme_list = payload.get("aweme_list") or []
        for aweme in aweme_list:
            if aweme.get("images"):
                # Photo-gallery posts ("图集") share this list endpoint with videos but have
                # no playable video; the aweme detail endpoint returns aweme_detail=null with
                # filter_reason="images_base" for these, which yt-dlp's DouyinIE surfaces as a
                # misleading "Fresh cookies are needed" error. Skip them at the source instead.
                continue
            yield aweme
        if not payload.get("has_more") or not aweme_list:
            return
        max_cursor = payload["max_cursor"]
        time.sleep(request_delay)
