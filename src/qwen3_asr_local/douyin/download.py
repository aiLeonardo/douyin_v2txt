#!/usr/bin/env python3
"""Download a Douyin video, saving available subtitles before the media file.

Called by fetch_transcript.process_url() (video path, when no platform subtitle exists) and
by daily_scan.py's pipeline; not a standalone CLI. Cookies are kept in the project-local
``credentials/douyin_cookie.json`` (Cookie-Editor JSON export format).
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yt_dlp

COOKIE_HEADER = "# Netscape HTTP Cookie File\n# This file is local-only. Do not commit it.\n"
OUTPUT_TEMPLATE = "douyin%(id)s.%(ext)s"


def ensure_cookie_file(path: Path) -> Path:
    """Create a persistent Cookie-Editor-style JSON file if it is absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("[]\n", encoding="utf-8")
    return path


@contextmanager
def yt_dlp_cookie_file(cookie_json: Path) -> Iterator[Path]:
    """Convert local JSON cookies to yt-dlp's Netscape format for this run only."""
    try:
        source: Any = json.loads(cookie_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Cookie JSON 无法解析：{cookie_json}") from error
    cookies = source.get("cookies", []) if isinstance(source, dict) else source
    if not isinstance(cookies, list):
        raise ValueError("cookie.json 应为 Cookie-Editor 导出的数组，或含 cookies 数组的对象")

    with tempfile.NamedTemporaryFile(mode="w", prefix="douyin-cookies-", suffix=".txt", encoding="utf-8", delete=False) as file:
        file.write(COOKIE_HEADER)
        for cookie in cookies:
            if not isinstance(cookie, dict) or not cookie.get("name"):
                continue
            domain = str(cookie.get("domain", ".douyin.com"))
            if cookie.get("httpOnly") and not domain.startswith("#HttpOnly_"):
                domain = "#HttpOnly_" + domain
            include_subdomains = "TRUE" if domain.lstrip("#HttpOnly_").startswith(".") else "FALSE"
            expires = int(cookie.get("expirationDate") or cookie.get("expires") or 0)
            secure = "TRUE" if cookie.get("secure", True) else "FALSE"
            path = str(cookie.get("path", "/"))
            value = str(cookie.get("value", ""))
            file.write(f"{domain}\t{include_subdomains}\t{path}\t{secure}\t{expires}\t{cookie['name']}\t{value}\n")
        temporary_path = Path(file.name)
    try:
        yield temporary_path
    finally:
        temporary_path.unlink(missing_ok=True)


def subtitle_options(cookie_file: Path, output_dir: Path) -> dict[str, Any]:
    return {
        "cookiefile": str(cookie_file),
        "outtmpl": str(output_dir / OUTPUT_TEMPLATE),
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["all"],
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
    }


def video_options(cookie_file: Path, output_dir: Path) -> dict[str, Any]:
    return {
        "cookiefile": str(cookie_file),
        "outtmpl": str(output_dir / OUTPUT_TEMPLATE),
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
    }


def subtitle_tracks(info: dict[str, Any]) -> list[str]:
    tracks: list[str] = []
    for field, label in (("subtitles", "人工字幕"), ("automatic_captions", "自动字幕")):
        for language, formats in (info.get(field) or {}).items():
            if formats:
                tracks.append(f"{label}: {language}")
    return tracks


def download(url: str, cookie_json: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)

    with yt_dlp_cookie_file(cookie_json) as cookie_file:
        # Inspect first, so subtitles are genuinely downloaded before the video.
        with yt_dlp.YoutubeDL({"cookiefile": str(cookie_file), "noplaylist": True, "quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)

        if not isinstance(info, dict):
            raise RuntimeError("未能解析视频信息")
        tracks = subtitle_tracks(info)
        if tracks:
            print("发现字幕轨道，将优先下载：" + "；".join(tracks))
            with yt_dlp.YoutubeDL(subtitle_options(cookie_file, output_dir)) as ydl:
                ydl.download([url])
        else:
            print("未发现平台提供的字幕轨道，开始下载视频。")

        with yt_dlp.YoutubeDL(video_options(cookie_file, output_dir)) as ydl:
            return ydl.download([url])
