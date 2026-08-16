#!/usr/bin/env python3
"""Maintain videos/index.json as the data source and render videos/index.md from it.

index.md is a generated view: never hand-edit it, edit index.json (or call
upsert_entry) instead — the next call to render_markdown() overwrites it whole.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_INDEX_JSON = "index.json"
DEFAULT_INDEX_MD = "index.md"
MD_HEADER = (
    "# 视频索引\n\n"
    "| 文件 | 主题标识 | 发布日期 | 时长 | 大小 | 字幕 |\n"
    "| --- | --- | --- | ---: | ---: | --- |\n"
)
MD_FOOTER = "\n\n> 视频文件使用 `douyin<视频ID>.mp4` 命名，确保文件名只包含英文字母和数字。\n"


def load_index(index_dir: Path) -> list[dict[str, Any]]:
    path = index_dir / DEFAULT_INDEX_JSON
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_index(index_dir: Path, entries: list[dict[str, Any]]) -> None:
    path = index_dir / DEFAULT_INDEX_JSON
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def published_at_from_info(info: dict[str, Any]) -> str | None:
    """Derive an ISO date (YYYY-MM-DD) from yt-dlp's info dict for the `published_at` field."""
    timestamp = info.get("timestamp")
    if timestamp is not None:
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
    upload_date = info.get("upload_date")  # YYYYMMDD
    if upload_date and len(upload_date) == 8:
        return f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"
    return None


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = round(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "—"
    mib = num_bytes / (1024 * 1024)
    return f"{mib:.1f} MB"


def render_markdown(entries: list[dict[str, Any]]) -> str:
    rows = []
    for entry in entries:
        mp4 = entry.get("mp4")
        file_cell = f"[{mp4}](./{mp4})" if mp4 else f"douyin{entry['id']}"
        title = " ".join(str(entry.get("title") or "").split())  # collapse newlines/whitespace
        title_cell = title.replace("|", "\\|")
        date_cell = entry.get("published_at") or "—"
        duration_cell = format_duration(entry.get("duration_seconds"))
        size_cell = format_size(entry.get("size_bytes"))
        label = "TXT（本地转写）" if entry.get("source") == "asr" else "TXT"
        subtitle_cell = f"[{label}](./{entry['txt']})"
        rows.append(f"| {file_cell} | {title_cell} | {date_cell} | {duration_cell} | {size_cell} | {subtitle_cell} |")
    return MD_HEADER + "\n".join(rows) + MD_FOOTER


def upsert_entry(index_dir: Path, entry: dict[str, Any]) -> None:
    """Insert or update (by entry["id"]) and rewrite both index.json and index.md."""
    entries = load_index(index_dir)
    for i, existing in enumerate(entries):
        if existing.get("id") == entry["id"]:
            entries[i] = entry
            break
    else:
        entries.append(entry)
    save_index(index_dir, entries)
    (index_dir / DEFAULT_INDEX_MD).write_text(render_markdown(entries), encoding="utf-8")
