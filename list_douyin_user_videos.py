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

Usage:
    uv run list_douyin_user_videos.py 'https://www.douyin.com/user/<sec_uid>' --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from curl_cffi import requests as cffi_requests

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_COOKIE_FILE = PROJECT_DIR / "credentials" / "douyin_cookie.json"
DEFAULT_PROXY = "http://127.0.0.1:10792"
API_URL = "https://www.douyin.com/aweme/v1/web/aweme/post/"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"


def load_cookies(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cookie_list = raw.get("cookies", []) if isinstance(raw, dict) else raw
    if not isinstance(cookie_list, list):
        raise ValueError("cookie.json 应为 Cookie-Editor 导出的数组，或含 cookies 数组的对象")
    return {c["name"]: c["value"] for c in cookie_list if isinstance(c, dict) and c.get("name")}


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("user", help="抖音主页链接，或直接传 sec_user_id")
    parser.add_argument("--cookies", type=Path, default=DEFAULT_COOKIE_FILE, help="Cookie-Editor 导出 JSON（默认 credentials/douyin_cookie.json）")
    parser.add_argument("--limit", type=int, default=10, help="最多列出的视频数（默认 10；传 0 表示列出全部）")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help=f"HTTP(S) 代理（默认 {DEFAULT_PROXY}；传空字符串禁用代理）")
    parser.add_argument("--output", type=Path, help="把视频链接（https://www.douyin.com/video/<id>）写入该文件，一行一个，可直接作为 fetch_transcript.py 的 url_file")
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
    sec_user_id = extract_sec_user_id(args.user)

    videos: list[dict[str, Any]] = []
    try:
        for aweme in iter_user_videos(sec_user_id, cookies, proxy=args.proxy or None):
            videos.append(aweme)
            if args.limit and len(videos) >= args.limit:
                break
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"共获取 {len(videos)} 条视频" + ("（已达 --limit 上限，可能还有更多）" if args.limit and len(videos) >= args.limit else ""))
    for index, aweme in enumerate(videos, start=1):
        title = aweme.get("item_title") or aweme.get("desc", "")
        print(f"{index}. [{aweme.get('aweme_id')}] {title}")

    if args.output:
        urls = [f"https://www.douyin.com/video/{aweme['aweme_id']}" for aweme in videos if aweme.get("aweme_id")]
        args.output.write_text("\n".join(urls) + "\n", encoding="utf-8")
        print(f"已写入 {len(urls)} 条链接 → {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
