#!/usr/bin/env python3
"""Seed db.py's `bloggers` table from the account's live following list.

Membership is derived fresh from the live following list on every run — every account
currently followed is watched, except sec_uids listed in config/watchlist_exclude.yaml (a
personal blocklist, gitignored, hand-maintained — flat list of { id, nickname } entries;
nickname is a human-readable label for finding entries in the file, not authoritative — the
real nickname is re-synced into MySQL bloggers.nickname on every run regardless; the runtime
reads this file to skip a blogger before ever pulling its video list, not just before scanning).
Because membership is recomputed from the live list instead of a hand-maintained allowlist,
unfollowing an account in the app removes it from the active watchlist starting the very next
run without editing this file. Re-running is idempotent (upsert by sec_uid) and picks up
nickname changes.

Every run also overwrites config/watchlist_all.yaml in full with the complete live following
list (id + nickname, unfiltered — includes currently-excluded accounts too) — a
code-writes-only, human-reads-only snapshot with nothing for the runtime to consume; it exists
purely so a human editing watchlist_exclude.yaml has somewhere to look up a blogger's sec_uid
instead of guessing.

Called by daily_scan.py as the first stage of the single `qwen3-asr` pipeline; not a standalone
CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

from ..config import PROJECT_DIR
from ..douyin import list_following
from ..douyin.cookies import load_cookies
from . import db

DEFAULT_EXCLUDE_FILE = PROJECT_DIR / "config" / "watchlist_exclude.yaml"
DEFAULT_ALL_FILE = PROJECT_DIR / "config" / "watchlist_all.yaml"


def load_excluded_ids(path: Path) -> set[str]:
    """Load the excluded sec_uid set from watchlist_exclude.yaml. A missing file means no
    exclusions rather than a hard failure — nothing downstream depends on this file existing,
    since watchlist membership itself comes from the live following list."""
    if not path.exists():
        return set()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        raise ValueError(f"{path} 顶层必须是排除条目列表，实际为 {type(raw).__name__}")
    excluded: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict) or "id" not in entry:
            print(f"  跳过无效的排除条目: {entry!r}", file=sys.stderr)
            continue
        excluded.add(entry["id"])
    return excluded


def _write_all_snapshot(path: Path, users: list[dict[str, Any]]) -> None:
    """Overwrite watchlist_all.yaml in full with every currently-followed account (id +
    nickname), sorted by nickname for easy scanning. Purely a human-lookup aid — the runtime
    never reads this file back."""
    entries = [
        {"id": user["sec_uid"], "nickname": user.get("nickname", "")}
        for user in sorted(users, key=lambda u: u.get("nickname") or "")
    ]
    header = (
        "# 实时关注列表快照：每次运行整份重写，不要手工编辑（改了也会被下次运行覆盖）。\n"
        "# 仅供人工查阅——要把某个博主加进 watchlist_exclude.yaml 时，来这里找它的 id。\n"
        "# 代码本身从不读取这个文件。\n"
    )
    path.write_text(header + yaml.safe_dump(entries, allow_unicode=True, sort_keys=False), encoding="utf-8")


def seed_bloggers(conn, *, cookie_path: Path, excluded_ids: set[str], proxy: str | None) -> set[str]:
    """Sync `bloggers` from the live following list. Every followed account not in
    excluded_ids gets upserted (added if new, refreshed if nickname changed); returns the set
    of sec_uids seeded this run. The caller passes this straight through to the scan stage as
    active_sec_uids, so an account unfollowed in the app (no longer in the live list) or newly
    added to the exclude file simply drops out of this returned set and stops being scanned —
    its DB row from earlier runs is left in place (bloggers/videos rows are never deleted), it
    just stops being active. Also refreshes watchlist_all.yaml with the complete unfiltered live
    list (see _write_all_snapshot()) — a human lookup aid, not something this pipeline reads."""
    cookies = load_cookies(cookie_path)
    user_id, sec_user_id = list_following.fetch_self_ids(cookies, proxy=proxy)
    all_users: list[dict[str, Any]] = []
    active_sec_uids: set[str] = set()
    for user in list_following.iter_following(user_id, sec_user_id, cookies, proxy=proxy):
        sec_uid = user.get("sec_uid")
        if not sec_uid:
            continue
        all_users.append(user)
        if sec_uid in excluded_ids:
            continue
        db.upsert_blogger(
            conn,
            sec_uid=sec_uid,
            nickname=user.get("nickname", ""),
            unique_id=user.get("unique_id") or user.get("short_id"),
        )
        active_sec_uids.add(sec_uid)
    _write_all_snapshot(DEFAULT_ALL_FILE, all_users)
    return active_sec_uids
