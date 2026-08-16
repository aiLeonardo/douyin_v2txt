#!/usr/bin/env python3
"""Batch pipeline: download Douyin videos and produce one .txt transcript per URL.

Each line in the URL file is either a creator homepage (douyin.com/user/<sec_uid>)
or a single video page. Homepage URLs are expanded into their most recent videos
via list_douyin_user_videos.iter_user_videos() (pure HTTP, no browser); video URLs
are passed straight through. For each resulting video URL, a platform subtitle
track is used directly when one exists (highest-trust source); Qwen3-ASR
transcription runs only when no subtitle track is available, with burned-in
subtitle OCR correction (see .specs/PLAN.md) layered on top via
transcribe.transcribe_source()'s ocr= path.

Usage:
    uv run fetch_transcript.py urls.txt
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yt_dlp

import list_douyin_user_videos
import subtitle_ocr
import transcribe
import video_index
from download_douyin import (
    DEFAULT_COOKIE_FILE,
    DEFAULT_OUTPUT_DIR,
    OUTPUT_TEMPLATE,
    ensure_cookie_file,
    video_options,
    yt_dlp_cookie_file,
)

# Manual tracks are preferred over automatic ones; within each, Chinese is
# preferred over English. select_subtitle_language() falls back to whatever
# track is available when none of these match.
SUBTITLE_LANGUAGE_PRIORITY = ["zh-Hans", "zh", "zh-CN", "zh-Hant", "en"]
INLINE_TAG = re.compile(r"<[^>]+>")
USER_HOMEPAGE_RE = re.compile(r"douyin\.com/user/([^/?#]+)")
VIDEO_ID_RE = re.compile(r"douyin\.com/video/(\d+)")

# yt-dlp's DouyinIE raises this same message for two different causes: (1) the
# aweme is a photo-gallery post with no playable video — expand_user_homepage()
# already filters these out via list_douyin_user_videos.iter_user_videos(), so
# this should be rare here; (2) the unsigned aweme detail endpoint occasionally
# throttling a cookie session under rapid consecutive requests (observed once:
# a request that failed mid-batch succeeded when retried alone minutes later).
# --request-delay paces requests to reduce (2); this retry absorbs it when it
# still happens, instead of aborting that video outright.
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


def expand_user_homepage(url: str, cookie_file: Path, *, proxy: str | None, limit: int) -> list[str]:
    """Resolve a creator homepage URL to its video URLs; pass any other URL through unchanged."""
    match = USER_HOMEPAGE_RE.search(url)
    if not match:
        return [url]
    sec_user_id = match.group(1)
    print(f"[主页] {url} → 展开视频列表（sec_user_id={sec_user_id}）")
    cookies = list_douyin_user_videos.load_cookies(cookie_file)
    video_urls = []
    for aweme in list_douyin_user_videos.iter_user_videos(sec_user_id, cookies, proxy=proxy):
        aweme_id = aweme.get("aweme_id")
        if not aweme_id:
            continue
        video_urls.append(f"https://www.douyin.com/video/{aweme_id}")
        if limit and len(video_urls) >= limit:
            break
    print(f"  展开出 {len(video_urls)} 个视频链接")
    return video_urls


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
            video_index.upsert_entry(output_dir, {
                "id": video_id,
                "title": info.get("title"),
                "published_at": video_index.published_at_from_info(info),
                "mp4": None,
                "txt": destination.name,
                "duration_seconds": info.get("duration"),
                "size_bytes": None,
                "source": "subtitle",
            })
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
        )
        transcribe.apply_replacements(record, replacements)
        transcribe.write_output(record, video_file.with_suffix(""))
        video_index.upsert_entry(output_dir, {
            "id": video_id,
            "title": info.get("title"),
            "published_at": video_index.published_at_from_info(info),
            "mp4": video_file.name,
            "txt": destination.name,
            "duration_seconds": info.get("duration"),
            "size_bytes": video_file.stat().st_size,
            "source": "asr",
        })
        print(f"  完成 → {destination}（来源：Qwen3-ASR）")
        return True


def read_urls(path: Path) -> list[str]:
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            urls.append(stripped)
    return urls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url_file", type=Path, help="文本文件，每行一个抖音链接（# 开头视为注释）")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="视频、字幕与转写输出目录")
    parser.add_argument("--cookies", type=Path, default=DEFAULT_COOKIE_FILE, help="本地 Cookie-Editor JSON 文件")
    parser.add_argument("--model", default=transcribe.DEFAULT_MODEL, help=f"无平台字幕时使用的 Qwen3-ASR 模型（默认：{transcribe.DEFAULT_MODEL}）")
    parser.add_argument("--language", default=None, help="ASR 语言提示；留空自动检测")
    parser.add_argument("--replace", dest="replacements", action="append", metavar="FROM=TO", help="ASR 结果的精确替换规则，可重复")
    parser.add_argument("--chunk-duration", type=float, default=1200.0, help="ASR 单段最大处理秒数（默认 1200）")
    parser.add_argument("--overwrite", action="store_true", help="重新生成已存在的 .txt")
    parser.add_argument("--verbose", action="store_true", help="显示 ASR 分块进度")
    parser.add_argument(
        "--no-ocr", dest="ocr", action="store_false",
        help="关闭无字幕视频的画面烧录字幕 OCR 校正（默认开启）",
    )
    parser.add_argument(
        "--ocr-frame-interval", type=float, default=subtitle_ocr.DEFAULT_FRAME_INTERVAL,
        help=f"OCR 抽帧间隔秒数（默认 {subtitle_ocr.DEFAULT_FRAME_INTERVAL}）",
    )
    parser.add_argument(
        "--ocr-diff-threshold", type=float, default=subtitle_ocr.DEFAULT_DIFF_THRESHOLD,
        help=f"判定画面变化、触发新一次 OCR 采样所需的灰度均值差（默认 {subtitle_ocr.DEFAULT_DIFF_THRESHOLD}）",
    )
    parser.add_argument(
        "--ocr-server-port", type=int, default=subtitle_ocr.DEFAULT_SERVER_PORT,
        help=f"本地 mlx-vlm-server 端口（默认 {subtitle_ocr.DEFAULT_SERVER_PORT}）",
    )
    parser.add_argument(
        "--ocr-model", default=subtitle_ocr.DEFAULT_OCR_MODEL,
        help=f"PaddleOCR-VL 的 MLX 模型仓库（默认 {subtitle_ocr.DEFAULT_OCR_MODEL}）",
    )
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="写出每段 ASR/OCR 融合记录到 .cache/diagnostics/（非最终产物，仅供调优核查）",
    )
    parser.set_defaults(ocr=True)
    parser.add_argument(
        "--user-videos-limit", type=int, default=10,
        help="URL 列表中每个博主主页最多展开的视频数（默认 10；传 0 表示展开该主页全部视频）",
    )
    parser.add_argument(
        "--proxy", default=list_douyin_user_videos.DEFAULT_PROXY,
        help=f"展开博主主页时用的 HTTP(S) 代理（默认 {list_douyin_user_videos.DEFAULT_PROXY}；传空字符串禁用）",
    )
    parser.add_argument(
        "--request-delay", type=float, default=5.0,
        help="每个视频处理完之后的等待秒数（默认 5；连续无间隔请求 aweme detail 接口容易被判定为频率异常，返回 403 要求“新鲜 cookie”）",
    )
    args = parser.parse_args()
    if args.user_videos_limit < 0:
        parser.error("--user-videos-limit must be >= 0")
    if args.request_delay < 0:
        parser.error("--request-delay must be >= 0")
    if args.chunk_duration <= 0:
        parser.error("--chunk-duration must be greater than zero")
    args.replacements = transcribe.parse_replacements(parser, args.replacements)
    return args


def main() -> int:
    args = parse_args()
    urls = read_urls(args.url_file.expanduser().resolve())
    if not urls:
        print("URL 列表为空。", file=sys.stderr)
        return 2

    cookie_file = ensure_cookie_file(args.cookies.expanduser().resolve())
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_urls: list[str] = []
    expand_failures = 0
    for url in urls:
        try:
            video_urls.extend(expand_user_homepage(url, cookie_file, proxy=args.proxy or None, limit=args.user_videos_limit))
        except Exception as error:
            print(f"  error: 展开 {url} 失败: {error}", file=sys.stderr)
            expand_failures += 1
    urls = video_urls
    if not urls:
        print("展开后没有可处理的视频链接。", file=sys.stderr)
        return 2

    diagnostics_dir = transcribe.DEFAULT_CACHE_DIR / "diagnostics" if args.diagnostics else None
    loaded_model: list[Any] = [None]

    def get_model() -> Any:
        if loaded_model[0] is None:
            print(f"Loading {args.model} with MLX/Metal…")
            loaded_model[0] = transcribe.load_asr_model(args.model)
        return loaded_model[0]

    failures = expand_failures
    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] {url}")
        did_network_work = False
        try:
            did_network_work = process_url(
                url,
                cookie_file,
                output_dir,
                get_model,
                model_name=args.model,
                language=args.language,
                system_prompt=None,
                replacements=args.replacements,
                chunk_duration=args.chunk_duration,
                verbose=args.verbose,
                overwrite=args.overwrite,
                ocr=args.ocr,
                ocr_frame_interval=args.ocr_frame_interval,
                ocr_diff_threshold=args.ocr_diff_threshold,
                ocr_server_port=args.ocr_server_port,
                ocr_model=args.ocr_model,
                diagnostics_dir=diagnostics_dir,
            )
        except (yt_dlp.utils.DownloadError, RuntimeError) as error:
            print(f"  error: {error}", file=sys.stderr)
            failures += 1
            did_network_work = True
        if did_network_work and index < len(urls) and args.request_delay > 0:
            time.sleep(args.request_delay)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
