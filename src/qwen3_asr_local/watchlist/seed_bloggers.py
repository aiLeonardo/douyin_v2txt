#!/usr/bin/env python3
"""Seed db.py's `bloggers` table from the account's live following list.

Only accounts present in the category map (default config/watchlist_categories.yaml —
gitignored, a personal sec_uid -> category mapping the user classified from their own follow
list) are seeded; everyone else in the following list is skipped. Re-running is idempotent
(upsert by sec_uid) and picks up nickname changes. Called by daily_scan.py as the first stage
of the single `qwen3-asr` pipeline; not a standalone CLI.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ..config import PROJECT_DIR
from ..douyin import list_following
from ..douyin.cookies import load_cookies
from . import db

DEFAULT_CATEGORIES_FILE = PROJECT_DIR / "config" / "watchlist_categories.yaml"


def load_category_map(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"分类映射文件不存在: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def seed_bloggers(conn, *, cookie_path: Path, categories_path: Path, proxy: str | None) -> tuple[int, int]:
    """Seed `bloggers` from the live following list. Returns (seeded, total_in_category_map)."""
    category_map = load_category_map(categories_path)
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
