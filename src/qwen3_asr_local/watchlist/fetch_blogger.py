#!/usr/bin/env python3
"""Full-history backfill for hand-picked bloggers: `qwen3-asr-backfill`.

A second entry point alongside `qwen3-asr` (daily_scan.py), for a different job: `qwen3-asr`
only ever surfaces *this week's* new videos from *currently-followed* bloggers (see its own
docstring) — a blogger's entire back-catalog, and any blogger not currently followed, is never
touched by it. This entry point does the opposite: given a hand-maintained list of blogger
profile links in config/backfill_bloggers.yaml, it walks each blogger's *entire* video history
(no per-blogger count limit, no "published this week" cutoff) through the same
transcribe -> summarize -> push pipeline daily_scan.py uses, reusing its stage functions
directly rather than reimplementing them.

Config-file driven, no CLI flags (same convention as `qwen3-asr`): config/backfill_bloggers.yaml
is a flat YAML list of Douyin profile URLs (human-maintained, no nickname needed — nickname is
resolved automatically, either reused from the bloggers table if the blogger is already
watched, or parsed from the video-list API's own author field for a brand-new blogger).

Idempotent and safe to run alongside `qwen3-asr`: videos.aweme_id is the sole primary key and
insert_discovered_video() uses INSERT IGNORE, so re-walking a blogger's full history on every
run never disturbs a video daily_scan.py (or an earlier backfill run) already advanced past
'discovered'.

Push and digest are deliberately NOT the shared weekly ones: daily_scan.week_digest_entries()
filters on published_at >= this Monday, which would silently drop nearly every backfilled video
(most predate this week). This module instead pushes every still-unpushed summarized video for
each processed blogger regardless of publish date (db.videos_summarized_for_blogger()), and
writes its own dated digest file under videos/digest/ instead of touching the week's file.

Usage:
    uv run qwen3-asr-backfill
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

from ..config import ASR_OCR_ENABLED, DOUYIN_COOKIE_FILE, DOUYIN_OUTPUT_DIR, DOUYIN_PROXY, PROJECT_DIR
from ..douyin import list_user_videos
from ..douyin.cookies import load_cookies
from ..douyin.download import ensure_cookie_file
from ..asr import transcribe
from . import daily_scan, db, summarize

DEFAULT_TARGETS_FILE = PROJECT_DIR / "config" / "backfill_bloggers.yaml"


def load_backfill_targets(path: Path) -> list[str]:
    """Load the flat list of Douyin profile URLs from backfill_bloggers.yaml. A missing file
    means no targets rather than a hard failure — this file is optional input, same as
    seed_bloggers.load_excluded_ids() treats a missing exclude file."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        raise ValueError(f"{path} 顶层必须是链接列表，实际为 {type(raw).__name__}")
    return [str(item) for item in raw if item]


def discover_all_videos(
    conn, cookies, sec_uid: str, *, proxy: str | None, request_delay: float,
    fallback_nickname: str | None, fallback_unique_id: str | None,
) -> tuple[str | None, str | None, int]:
    """Page a blogger's *entire* video history — no early stop on a known aweme_id or a
    publish-date cutoff, unlike daily_scan.discover_new_videos(); relies on
    insert_discovered_video()'s INSERT IGNORE for idempotency instead. Returns the nickname/
    unique_id resolved for this blogger (the fallback values if the blogger's already watched,
    else parsed from the first aweme's own `author` field) and how many videos were newly
    inserted this run.

    For a brand-new blogger (no fallback_nickname), upsert_blogger() is called the moment the
    nickname is resolved from the first aweme — before that aweme's own insert_discovered_video()
    call — since videos.sec_uid has a FK to bloggers(sec_uid) and insert_discovered_video() uses
    INSERT IGNORE, which silently drops (rather than errors on) a row violating that FK if the
    bloggers row doesn't exist yet."""
    nickname = fallback_nickname
    unique_id = fallback_unique_id
    new_count = 0
    for aweme in list_user_videos.iter_user_videos(sec_uid, cookies, proxy=proxy, request_delay=request_delay):
        aweme_id = aweme.get("aweme_id")
        if not aweme_id:
            continue
        if nickname is None:
            author = aweme.get("author") or {}
            nickname = author.get("nickname") or sec_uid
            unique_id = author.get("unique_id") or author.get("short_id") or unique_id
            db.upsert_blogger(conn, sec_uid=sec_uid, nickname=nickname, unique_id=unique_id)
        db.insert_discovered_video(
            conn,
            aweme_id=aweme_id,
            sec_uid=sec_uid,
            nickname=nickname,
            title=aweme.get("desc"),
            published_at=str(aweme.get("create_time") or ""),
            video_url=f"https://www.douyin.com/video/{aweme_id}",
        )
        new_count += 1
    return nickname, unique_id, new_count


def _run() -> int:
    cookie_file = ensure_cookie_file(DOUYIN_COOKIE_FILE.expanduser().resolve())
    output_dir = DOUYIN_OUTPUT_DIR.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    proxy = DOUYIN_PROXY or None

    targets = load_backfill_targets(DEFAULT_TARGETS_FILE)
    if not targets:
        print(f"{DEFAULT_TARGETS_FILE} 为空或不存在：没有需要补录的博主", file=sys.stderr)
        return 2
    print(f"[名单] {DEFAULT_TARGETS_FILE} 共 {len(targets)} 个链接\n")

    conn = db.connect()
    cookies = load_cookies(cookie_file)

    processed_sec_uids: list[str] = []
    seen_sec_uids: set[str] = set()
    for url in targets:
        sec_uid = list_user_videos.extract_sec_user_id(url)
        if sec_uid in seen_sec_uids:
            # config/backfill_bloggers.yaml 里同一博主的重复/别名链接——已在本轮处理过，
            # 跳过以免其已 summarized 的视频在下面的推送阶段被重复发送到微信。
            print(f"[{sec_uid}] 跳过：本次运行中已处理过（配置存在重复链接）")
            continue
        seen_sec_uids.add(sec_uid)
        existing = db.get_blogger(conn, sec_uid)
        try:
            try:
                nickname, unique_id, new_count = discover_all_videos(
                    conn, cookies, sec_uid, proxy=proxy, request_delay=daily_scan.DEFAULT_REQUEST_DELAY,
                    fallback_nickname=existing["nickname"] if existing else None,
                    fallback_unique_id=existing["unique_id"] if existing else None,
                )
            except Exception as error:
                print(f"[{sec_uid}] error: 拉取视频列表失败: {error}", file=sys.stderr)
                continue
            if nickname is None:
                print(f"[{sec_uid}] error: 该博主没有任何可见视频，无法解析昵称，跳过", file=sys.stderr)
                continue
            db.upsert_blogger(conn, sec_uid=sec_uid, nickname=nickname, unique_id=unique_id)
            db.mark_scanned(conn, sec_uid)
            processed_sec_uids.append(sec_uid)
            print(f"[{nickname}] 全历史扫描完成，新发现 {new_count} 条")
        finally:
            # 无论本次拉取成功、失败还是无可见视频，discover_all_videos() 都已经对 Douyin
            # 发起过网络请求——用 finally 保证限速间隔不会被上面任一 continue 路径跳过。
            time.sleep(daily_scan.DEFAULT_REQUEST_DELAY)
    print(f"\n共处理 {len(processed_sec_uids)} 位博主\n")

    if not processed_sec_uids:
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

    # 不复用 daily_scan.week_digest_entries()：它按 published_at >= 本周一过滤，补录的历史
    # 视频几乎全部会被这个过滤条件排除。这里改为按已处理的 sec_uid 直接取该博主全部
    # status='summarized' 的视频，不管发布日期。
    all_entries: list[dict[str, Any]] = []
    for sec_uid in processed_sec_uids:
        for row in db.videos_summarized_for_blogger(conn, sec_uid):
            all_entries.append({
                "aweme_id": row["aweme_id"], "title": row["title"], "video_url": row["video_url"],
                "nickname": row["nickname"], "summary": row["summary"],
                "pushed": row["pushed_at"] is not None, "pushed_batches": row["pushed_batches"],
            })

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest_path = daily_scan.write_digest(
        all_entries, output_dir,
        title=f"博主历史补录摘要（{run_ts}）", filename_stem=f"backfill_{run_ts}",
    )
    pending = [entry for entry in all_entries if not entry["pushed"]]
    if digest_path:
        print(f"补录摘要（共 {len(all_entries)} 条，待推送 {len(pending)} 条）→ {digest_path}")
    daily_scan.push_pending(conn, pending)

    conn.close()
    return 0


def main() -> int:
    # 与 qwen3-asr 同样的约定：不接受任何参数，博主名单固定从 config/backfill_bloggers.yaml
    # 读取（人工维护），--help 之外传任何参数都会被 argparse 拒绝。
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log_path, original_stdout, original_stderr = daily_scan._start_run_log(prefix="backfill")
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
