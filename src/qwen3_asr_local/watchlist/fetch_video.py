#!/usr/bin/env python3
"""Ad-hoc single-video backfill: `qwen3-asr-video`.

A third entry point alongside `qwen3-asr` (weekly incremental, currently-followed bloggers
only) and `qwen3-asr-backfill` (one watchlisted blogger's entire history): this one is for
individual videos that fit neither — e.g. a specific video shared by someone else, whose
uploader may not be on the watchlist at all. Given a hand-maintained flat list of video links
in config/backfill_videos.yaml (short links like https://v.douyin.com/XXXX/ work directly —
yt-dlp resolves the redirect itself), it resolves each link's aweme_id and author info via one
yt-dlp metadata-only call, then runs it through the same transcribe -> summarize -> push
pipeline the other two entry points use.

Config-file driven, no CLI flags (same convention as the other two entry points):
config/backfill_videos.yaml is a flat YAML list of Douyin video URLs.

Author/blogger info (sec_uid/nickname/unique_id) comes straight from yt-dlp's own extracted
info for each video (the `channel_id`/`channel`/`uploader` fields — see
yt_dlp.extractor.tiktok.DouyinIE's info_dict mapping) rather than requiring the uploader to
already be a watched blogger; a video's canonical https://www.douyin.com/video/<aweme_id> URL
(not the short link) is what actually gets stored, so fetch_transcript.guess_video_id()'s
network-free-skip optimization applies on reruns exactly as it does for videos discovered by
the other two entry points.

Idempotent and safe to run alongside the other two entry points, for the same reason:
videos.aweme_id is the sole primary key and insert_discovered_video() uses INSERT IGNORE.
Resolving each configured link's aweme_id still costs one metadata-only network call per run
regardless of whether that video was already fully processed — config/backfill_videos.yaml is
expected to stay small (a handful of ad-hoc links), so this isn't optimized away.

Usage:
    uv run qwen3-asr-video
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
import yt_dlp

from ..asr import transcribe
from ..config import ASR_OCR_ENABLED, DOUYIN_COOKIE_FILE, DOUYIN_OUTPUT_DIR, PROJECT_DIR
from ..douyin.download import ensure_cookie_file, yt_dlp_cookie_file
from . import daily_scan, db, summarize

DEFAULT_TARGETS_FILE = PROJECT_DIR / "config" / "backfill_videos.yaml"


def load_video_targets(path: Path) -> list[str]:
    """Load the flat list of Douyin video URLs from backfill_videos.yaml. A missing file means
    no targets rather than a hard failure, same convention as fetch_blogger.load_backfill_targets()."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        raise ValueError(f"{path} 顶层必须是链接列表，实际为 {type(raw).__name__}")
    return [str(item) for item in raw if item]


def resolve_video(url: str, cookie_file: Path) -> dict[str, Any]:
    """Resolve one Douyin video URL (short link or canonical) to its aweme_id/author info via
    one yt-dlp metadata-only call — this is what lets a short link like
    https://v.douyin.com/XXXX/ work directly, without this project resolving the redirect
    itself. Field names verified against yt_dlp.extractor.tiktok.DouyinIE's own info_dict
    mapping: channel/channel_id/uploader/timestamp."""
    with yt_dlp_cookie_file(cookie_file) as netscape_cookie_file:
        with yt_dlp.YoutubeDL({"cookiefile": str(netscape_cookie_file), "noplaylist": True, "quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
    if not isinstance(info, dict):
        raise RuntimeError(f"未能解析视频信息：{url}")
    aweme_id = str(info["id"])
    return {
        "aweme_id": aweme_id,
        "sec_uid": info.get("channel_id"),
        "nickname": info.get("channel"),
        "unique_id": info.get("uploader"),
        "title": info.get("description") or info.get("title"),
        "published_at": str(info.get("timestamp") or ""),
        "video_url": f"https://www.douyin.com/video/{aweme_id}",
    }


def _run() -> int:
    cookie_file = ensure_cookie_file(DOUYIN_COOKIE_FILE.expanduser().resolve())
    output_dir = DOUYIN_OUTPUT_DIR.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = load_video_targets(DEFAULT_TARGETS_FILE)
    if not targets:
        print(f"{DEFAULT_TARGETS_FILE} 为空或不存在：没有需要处理的视频链接", file=sys.stderr)
        return 2
    print(f"[名单] {DEFAULT_TARGETS_FILE} 共 {len(targets)} 个链接\n")

    conn = db.connect()

    processed_aweme_ids: list[str] = []
    seen_aweme_ids: set[str] = set()
    for url in targets:
        try:
            try:
                resolved = resolve_video(url, cookie_file)
            except Exception as error:
                print(f"[{url}] error: 解析视频信息失败: {error}", file=sys.stderr)
                continue
            if not resolved["sec_uid"] or not resolved["nickname"]:
                print(f"[{url}] error: 未能解析作者信息（sec_uid/nickname），跳过", file=sys.stderr)
                continue
            aweme_id = resolved["aweme_id"]
            if aweme_id in seen_aweme_ids:
                # config/backfill_videos.yaml 里指向同一视频的重复/别名短链——已处理过，
                # 跳过以免它在下面的推送阶段被重复发送到微信。
                print(f"[{aweme_id}] 跳过：本次运行中已处理过（配置存在重复链接）")
                continue
            seen_aweme_ids.add(aweme_id)
            db.upsert_blogger(
                conn, sec_uid=resolved["sec_uid"], nickname=resolved["nickname"], unique_id=resolved["unique_id"],
            )
            db.insert_discovered_video(
                conn,
                aweme_id=aweme_id, sec_uid=resolved["sec_uid"], nickname=resolved["nickname"],
                title=resolved["title"], published_at=resolved["published_at"], video_url=resolved["video_url"],
            )
            processed_aweme_ids.append(aweme_id)
            print(f"[{resolved['nickname']}] {aweme_id} 已登记")
        finally:
            # resolve_video() 里的 yt-dlp 元数据调用已经打过一次网络请求——无论后续解析
            # 成功、失败还是重复跳过，都用 finally 保证限速间隔不被上面任一 continue 跳过。
            time.sleep(daily_scan.DEFAULT_REQUEST_DELAY)
    print(f"\n共处理 {len(processed_aweme_ids)} 条视频链接\n")

    if not processed_aweme_ids:
        conn.close()
        return 2

    loaded_model: list[Any] = [None]

    def get_model() -> Any:
        if loaded_model[0] is None:
            print(f"Loading {transcribe.DEFAULT_MODEL} with MLX/Metal…")
            loaded_model[0] = transcribe.load_asr_model(transcribe.DEFAULT_MODEL)
        return loaded_model[0]

    loaded_aligner_model: list[Any] = [None]

    def get_aligner_model() -> Any:
        if loaded_aligner_model[0] is None:
            print(f"Loading {transcribe.DEFAULT_ALIGNER_MODEL} with MLX/Metal…")
            loaded_aligner_model[0] = transcribe.load_forced_aligner_model(transcribe.DEFAULT_ALIGNER_MODEL)
        return loaded_aligner_model[0]

    daily_scan.transcribe_pending(
        conn, cookie_file, output_dir,
        model_name=transcribe.DEFAULT_MODEL, get_model=get_model, get_aligner_model=get_aligner_model,
        chunk_duration=daily_scan.DEFAULT_CHUNK_DURATION, ocr=ASR_OCR_ENABLED,
        request_delay=daily_scan.DEFAULT_REQUEST_DELAY,
    )
    print()

    llm_model = summarize.pick_default_model(summarize.DEFAULT_BASE_URL, summarize.DEFAULT_API_KEY)
    daily_scan.summarize_pending(
        conn, output_dir, base_url=summarize.DEFAULT_BASE_URL, api_key=summarize.DEFAULT_API_KEY, model=llm_model,
    )
    print()

    # 每条视频独立取库里的最新状态（而不是复用发现阶段拿到的旧值）——status 只有推进到
    # summarized 才进摘要/推送，转写为空等 error 分支产出的视频不应该出现在这里。
    all_entries: list[dict[str, Any]] = []
    for aweme_id in processed_aweme_ids:
        row = db.get_video(conn, aweme_id)
        if row is None or row["status"] != "summarized":
            continue
        all_entries.append({
            "aweme_id": row["aweme_id"], "title": row["title"], "video_url": row["video_url"],
            "nickname": row["nickname"], "summary": row["summary"],
            "pushed": row["pushed_at"] is not None, "pushed_batches": row["pushed_batches"],
        })

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest_path = daily_scan.write_digest(
        all_entries, output_dir,
        title=f"单条视频补录摘要（{run_ts}）", filename_stem=f"videos_{run_ts}",
    )
    pending = [entry for entry in all_entries if not entry["pushed"]]
    if digest_path:
        print(f"补录摘要（共 {len(all_entries)} 条，待推送 {len(pending)} 条）→ {digest_path}")
    daily_scan.push_pending(conn, pending)

    conn.close()
    return 0


def main() -> int:
    # 与另外两个入口同样的约定：不接受任何参数，视频链接固定从
    # config/backfill_videos.yaml 读取（人工维护），--help 之外传任何参数都会被 argparse 拒绝。
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log_path, original_stdout, original_stderr = daily_scan._start_run_log(prefix="video")
    print(f"[开始] → 日志 {log_path}")
    try:
        exit_code = _run()
        print(f"[结束] exit_code={exit_code}")
        return exit_code
    except Exception:
        print("[FATAL] 运行中断，未捕获的异常：")
        print(traceback.format_exc())
        return 1
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr


if __name__ == "__main__":
    raise SystemExit(main())
