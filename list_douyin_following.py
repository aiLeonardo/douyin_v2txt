#!/usr/bin/env python3
"""List the accounts the logged-in Douyin account follows — pure HTTP, no browser required.

Ground truth (request-nodriver/douyin_self_following2.json, captured with a real headed
browser session under .claude/skills/parameter-empirical/): both `aweme/v1/web/user/profile/self/`
(resolves the logged-in account's own uid/sec_uid) and `aweme/v1/web/user/following/list/`
(paginated following list) accept the same cookie-only fallback as the post-list endpoint in
list_douyin_user_videos.py — omitting `a_bogus`/`msToken`/`verifyFp` entirely still returns
status_code=0 with real data; verified against the browser-rendered "关注 (110)" modal (same
account order, same nicknames, same total count).

Usage:
    uv run list_douyin_following.py
    uv run list_douyin_following.py --limit 0 --output following.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

from curl_cffi import requests as cffi_requests

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_COOKIE_FILE = PROJECT_DIR / "credentials" / "douyin_cookie.json"
DEFAULT_PROXY = "http://127.0.0.1:10792"
SELF_PROFILE_URL = "https://www.douyin.com/aweme/v1/web/user/profile/self/"
FOLLOWING_LIST_URL = "https://www.douyin.com/aweme/v1/web/user/following/list/"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"


def load_cookies(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cookie_list = raw.get("cookies", []) if isinstance(raw, dict) else raw
    if not isinstance(cookie_list, list):
        raise ValueError("cookie.json 应为 Cookie-Editor 导出的数组，或含 cookies 数组的对象")
    return {c["name"]: c["value"] for c in cookie_list if isinstance(c, dict) and c.get("name")}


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cookies", type=Path, default=DEFAULT_COOKIE_FILE, help="Cookie-Editor 导出 JSON（默认 credentials/douyin_cookie.json）")
    parser.add_argument("--limit", type=int, default=0, help="最多列出的博主数（默认 0 表示列出全部）")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help=f"HTTP(S) 代理（默认 {DEFAULT_PROXY}；传空字符串禁用代理）")
    parser.add_argument("--output", type=Path, help="把每行 昵称/抖音号/主页链接 写入该文件")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    return args


def main() -> int:
    args = parse_args()
    cookie_path = args.cookies.expanduser().resolve()
    if not cookie_path.exists():
        print(f"error: cookie 文件不存在: {cookie_path}", file=sys.stderr)
        return 2
    cookies = load_cookies(cookie_path)
    proxy = args.proxy or None

    try:
        user_id, sec_user_id = fetch_self_ids(cookies, proxy=proxy)
        followings: list[dict[str, Any]] = []
        for user in iter_following(user_id, sec_user_id, cookies, proxy=proxy):
            followings.append(user)
            if args.limit and len(followings) >= args.limit:
                break
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"共关注 {len(followings)} 位博主" + ("（已达 --limit 上限，可能还有更多）" if args.limit and len(followings) >= args.limit else ""))
    for index, user in enumerate(followings, start=1):
        nickname = user.get("nickname", "")
        unique_id = user.get("unique_id") or user.get("short_id") or ""
        signature = (user.get("signature") or "").replace("\n", " ")
        suffix = f"（抖音号: {unique_id}）" if unique_id else ""
        print(f"{index}. {nickname}{suffix} {signature}".rstrip())

    if args.output:
        lines = []
        for user in followings:
            nickname = user.get("nickname", "")
            unique_id = user.get("unique_id") or user.get("short_id") or ""
            sec_uid = user.get("sec_uid", "")
            lines.append(f"{nickname}\t{unique_id}\thttps://www.douyin.com/user/{sec_uid}")
        args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"已写入 {len(lines)} 条记录 → {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
