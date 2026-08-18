#!/usr/bin/env python3
"""Seed db.py's `bloggers` table from the account's live following list.

Only accounts present in the category map (default config/watchlist_categories.yaml —
gitignored, a personal watchlist grouped by category, each blogger an { id, nickname,
excluded? } entry keyed by sec_uid) are seeded; everyone else in the following list, and
any entry marked `excluded: true`, is skipped. Re-running is idempotent (upsert by sec_uid)
and picks up nickname changes. Called by daily_scan.py as the first stage of the single
`qwen3-asr` pipeline; not a standalone CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from ..config import PROJECT_DIR
from ..douyin import list_following
from ..douyin.cookies import load_cookies
from . import db

DEFAULT_CATEGORIES_FILE = PROJECT_DIR / "config" / "watchlist_categories.yaml"


def load_category_map(path: Path) -> dict[str, str]:
    """Load sec_uid -> category from watchlist_categories.yaml. Degrades gracefully at the
    entry level, not just the whole-file level: a malformed individual entry (not a mapping,
    or missing `id`) is skipped with a warning rather than crashing the whole run, and a
    sec_uid accidentally listed under two categories keeps whichever category it was first
    seen under, with a warning naming the collision — silently letting the later one win would
    hide a likely copy-paste mistake in a gitignored, hand-edited file."""
    if not path.exists():
        raise FileNotFoundError(f"分类映射文件不存在: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} 顶层必须是「分类 -> 条目列表」的映射，实际为 {type(raw).__name__}")
    category_map: dict[str, str] = {}
    for category, entries in raw.items():
        for entry in entries or []:
            if not isinstance(entry, dict) or "id" not in entry:
                print(f"  跳过分类 {category!r} 下的无效条目: {entry!r}", file=sys.stderr)
                continue
            if entry.get("excluded"):
                continue
            sec_uid = entry["id"]
            if sec_uid in category_map and category_map[sec_uid] != category:
                print(
                    f"  警告: sec_uid {sec_uid} 同时出现在分类 {category_map[sec_uid]!r} 和 {category!r} 下，"
                    f"保留 {category_map[sec_uid]!r}",
                    file=sys.stderr,
                )
                continue
            category_map[sec_uid] = category
    return category_map


def seed_bloggers(conn, *, cookie_path: Path, category_map: dict[str, str], proxy: str | None) -> tuple[int, int]:
    """Seed `bloggers` from the live following list. Returns (seeded, total_in_category_map).

    Takes an already-loaded category_map rather than a file path — the caller (daily_scan.py's
    _run()) also needs this same map to derive active_sec_uids, so it loads
    watchlist_categories.yaml once via load_category_map() and passes the result in here,
    instead of this function re-reading and re-parsing the file itself."""
    cookies = load_cookies(cookie_path)
    user_id, sec_user_id = list_following.fetch_self_ids(cookies, proxy=proxy)
    seeded = 0
    for user in list_following.iter_following(user_id, sec_user_id, cookies, proxy=proxy):
        sec_uid = user.get("sec_uid")
        if not sec_uid or sec_uid not in category_map:
            continue
        db.upsert_blogger(
            conn,
            sec_uid=sec_uid,
            nickname=user.get("nickname", ""),
            unique_id=user.get("unique_id") or user.get("short_id"),
            category=category_map[sec_uid],
        )
        seeded += 1
    return seeded, len(category_map)
