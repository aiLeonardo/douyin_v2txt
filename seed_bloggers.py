#!/usr/bin/env python3
"""Seed db.py's `bloggers` table from the account's live following list.

Only accounts present in the category map (`--categories`, default
videos/watchlist_categories.json — gitignored, a personal sec_uid -> category mapping the
user classified from their own follow list) are seeded; everyone else in the following list
is skipped. Re-running is idempotent (upsert by sec_uid) and picks up nickname changes.

Usage:
    uv run seed_bloggers.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import db
import list_douyin_following

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CATEGORIES_FILE = PROJECT_DIR / "videos" / "watchlist_categories.json"


def load_category_map(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"分类映射文件不存在: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cookies", type=Path, default=list_douyin_following.DEFAULT_COOKIE_FILE)
    parser.add_argument("--proxy", default=list_douyin_following.DEFAULT_PROXY)
    parser.add_argument("--categories", type=Path, default=DEFAULT_CATEGORIES_FILE, help="sec_uid -> 分类 的 JSON 映射")
    parser.add_argument("--db-host", default=db.DEFAULT_DB_CONFIG["host"])
    parser.add_argument("--db-port", type=int, default=db.DEFAULT_DB_CONFIG["port"])
    parser.add_argument("--db-user", default=db.DEFAULT_DB_CONFIG["user"])
    parser.add_argument("--db-password", default=db.DEFAULT_DB_CONFIG["password"])
    parser.add_argument("--db-name", default=db.DEFAULT_DB_CONFIG["database"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cookie_path = args.cookies.expanduser().resolve()
    if not cookie_path.exists():
        print(f"error: cookie 文件不存在: {cookie_path}", file=sys.stderr)
        return 2
    category_map = load_category_map(args.categories)

    cookies = list_douyin_following.load_cookies(cookie_path)
    proxy = args.proxy or None
    user_id, sec_user_id = list_douyin_following.fetch_self_ids(cookies, proxy=proxy)

    conn = db.connect(host=args.db_host, port=args.db_port, user=args.db_user, password=args.db_password, database=args.db_name)
    seeded = 0
    for user in list_douyin_following.iter_following(user_id, sec_user_id, cookies, proxy=proxy):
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
    conn.close()

    print(f"已写入 {seeded}/{len(category_map)} 位博主到 MySQL {args.db_host}:{args.db_port}/{args.db_name}")
    if seeded < len(category_map):
        print("  提示：部分 sec_uid 未在当前关注列表中命中（可能已取消关注），已跳过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
