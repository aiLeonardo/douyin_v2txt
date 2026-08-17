#!/usr/bin/env python3
"""Process one Douyin video URL end to end: platform subtitle when available, otherwise
download + Qwen3-ASR (with burned-in subtitle OCR correction layered on top via
transcribe.transcribe_source()'s ocr= path). process_url() is called by daily_scan.py's
transcribe_pending() for every discovered video; not a standalone CLI.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

import yt_dlp

from ..asr import transcribe
from .download import OUTPUT_TEMPLATE, video_options, yt_dlp_cookie_file

# Manual tracks are preferred over automatic ones; within each, Chinese is
# preferred over English. select_subtitle_language() falls back to whatever
# track is available when none of these match.
SUBTITLE_LANGUAGE_PRIORITY = ["zh-Hans", "zh", "zh-CN", "zh-Hant", "en"]
INLINE_TAG = re.compile(r"<[^>]+>")
VIDEO_ID_RE = re.compile(r"douyin\.com/video/(\d+)")

# yt-dlp's DouyinIE raises this same message for two different causes: (1) the aweme is a
# photo-gallery post with no playable video — daily_scan.py's discover_new_videos() already
# filters these out via list_user_videos.iter_user_videos(), so this should be rare here;
# (2) the unsigned aweme detail endpoint occasionally throttling a cookie session under rapid
# consecutive requests (observed once: a request that failed mid-batch succeeded when retried
# alone minutes later). daily_scan.py's DEFAULT_REQUEST_DELAY paces requests to reduce (2); this
# retry absorbs it when it still happens, instead of aborting that video outright.
RATE_LIMIT_MARKER = "Fresh cookies"


def guess_video_id(url: str) -> str | None:
    match = VIDEO_ID_RE.search(url)
    return match.group(1) if match else None


def call_with_rate_limit_retry(fn: Callable[[], Any], *, label: str, retries: int = 3, backoff: float = 20.0) -> Any:
    """Run fn(), retrying with increasing backoff if Douyin's detail endpoint throttles us."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except yt_dlp.utils.DownloadError as error:
            if RATE_LIMIT_MARKER not in str(error) or attempt == retries:
                raise
            wait = backoff * (attempt + 1)
            print(f"  [{label}] 疑似触发频率限制，{wait:.0f}s 后重试（第 {attempt + 1}/{retries} 次）…")
            time.sleep(wait)


def select_subtitle_language(info: dict[str, Any]) -> tuple[str, str] | None:
    """Pick the best available subtitle track: manual over automatic, Chinese over English."""
    for field in ("subtitles", "automatic_captions"):
        tracks = info.get(field) or {}
        for language in SUBTITLE_LANGUAGE_PRIORITY:
            if tracks.get(language):
                return field, language
    for field in ("subtitles", "automatic_captions"):
        tracks = info.get(field) or {}
        if tracks:
            return field, next(iter(tracks))
    return None


def subtitle_download_options(cookie_file: Path, output_dir: Path, field: str, language: str) -> dict[str, Any]:
    return {
        "cookiefile": str(cookie_file),
        "outtmpl": str(output_dir / OUTPUT_TEMPLATE),
        "skip_download": True,
        "writesubtitles": field == "subtitles",
        "writeautomaticsub": field == "automatic_captions",
        "subtitleslangs": [language],
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
    }


def find_subtitle_file(output_dir: Path, video_id: str, language: str) -> Path | None:
    matches = sorted(output_dir.glob(f"douyin{video_id}.{language}.*"))
    return matches[0] if matches else None


def subtitle_to_text(path: Path) -> str:
    """Convert a downloaded VTT/SRT subtitle file to deduplicated plain text."""
    lines: list[str] = []
    previous: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = INLINE_TAG.sub("", raw_line).strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        if line == "WEBVTT" or line.startswith(("NOTE", "STYLE", "REGION", "Kind:", "Language:")):
            continue
        if line != previous:
            lines.append(line)
            previous = line
    return " ".join(lines).strip() + "\n"


def process_url(
    url: str,
    cookie_file: Path,
    output_dir: Path,
    get_model: Callable[[], Any],
    *,
    model_name: str,
    language: str | None,
    system_prompt: str | None,
    replacements: list[tuple[str, str]],
    chunk_duration: float,
    verbose: bool,
    overwrite: bool,
    ocr: bool,
    ocr_frame_interval: float,
    ocr_diff_threshold: float,
    ocr_server_port: int,
    ocr_model: str,
    diagnostics_dir: Path | None,
    get_aligner_model: Callable[[], Any] | None = None,
) -> bool:
    """Process one video URL. Returns True if it made real network calls, False if skipped."""
    # Skip without touching the network at all when the URL's own video ID shows
    # the output already exists — reruns over an already-mostly-done url_file
    # would otherwise still spend one detail-endpoint call per already-finished
    # video just to check, adding to the same rate limit budget as new work.
    guessed_id = guess_video_id(url)
    if guessed_id is not None:
        guessed_destination = output_dir / f"douyin{guessed_id}.txt"
        if guessed_destination.exists() and not overwrite:
            print(f"  跳过：{guessed_destination.name} 已存在（使用 --overwrite 重新生成）")
            return False

    with yt_dlp_cookie_file(cookie_file) as netscape_cookie_file:
        with yt_dlp.YoutubeDL({"cookiefile": str(netscape_cookie_file), "noplaylist": True, "quiet": True}) as ydl:
            info = call_with_rate_limit_retry(lambda: ydl.extract_info(url, download=False), label=f"{guessed_id or url} 元数据")
        if not isinstance(info, dict):
            raise RuntimeError(f"未能解析视频信息：{url}")
        video_id = str(info["id"])
        destination = output_dir / f"douyin{video_id}.txt"
        if destination.exists() and not overwrite:
            print(f"  跳过：{destination.name} 已存在（使用 --overwrite 重新生成）")
            return True

        choice = select_subtitle_language(info)
        if choice is not None:
            field, subtitle_language = choice
            print(f"[{video_id}] 发现平台字幕（{field}/{subtitle_language}），下载字幕并直接使用，跳过 ASR。")
            with yt_dlp.YoutubeDL(subtitle_download_options(netscape_cookie_file, output_dir, field, subtitle_language)) as ydl:
                call_with_rate_limit_retry(lambda: ydl.download([url]), label=f"{video_id} 字幕下载")
            subtitle_file = find_subtitle_file(output_dir, video_id, subtitle_language)
            if subtitle_file is None:
                raise RuntimeError(f"[{video_id}] 字幕下载声明成功，但未找到字幕文件")
            destination.write_text(subtitle_to_text(subtitle_file), encoding="utf-8")
            subtitle_file.unlink(missing_ok=True)
            print(f"  完成 → {destination}（来源：平台字幕）")
            return True

        print(f"[{video_id}] 未发现平台字幕，下载视频并转 Qwen3-ASR。")
        with yt_dlp.YoutubeDL(video_options(netscape_cookie_file, output_dir)) as ydl:
            call_with_rate_limit_retry(lambda: ydl.download([url]), label=f"{video_id} 视频下载")
        video_file = output_dir / f"douyin{video_id}.mp4"
        if not video_file.exists():
            raise RuntimeError(f"[{video_id}] 视频下载声明成功，但未找到 {video_file}")

        record = transcribe.transcribe_source(
            get_model(),
            video_file,
            model_name=model_name,
            language=language,
            chunk_duration=chunk_duration,
            system_prompt=system_prompt,
            verbose=verbose,
            ocr=ocr,
            ocr_frame_interval=ocr_frame_interval,
            ocr_diff_threshold=ocr_diff_threshold,
            ocr_server_port=ocr_server_port,
            ocr_model=ocr_model,
            diagnostics_dir=diagnostics_dir,
            get_aligner_model=get_aligner_model,
        )
        transcribe.apply_replacements(record, replacements)
        transcribe.write_output(record, video_file.with_suffix(""))
        print(f"  完成 → {destination}（来源：Qwen3-ASR）")
        return True
