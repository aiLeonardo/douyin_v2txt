#!/usr/bin/env python3
"""Daily watchlist scan: new videos from watched bloggers -> transcript -> LLM summary -> MySQL.

Three stages, each skippable independently (--skip-scan / --skip-transcribe / --skip-summarize)
so a failed run can resume at the right stage instead of redoing finished work:

  1. scan        for each blogger in db.py's `bloggers` table (seeded by seed_bloggers.py),
                  page list_douyin_user_videos.iter_user_videos() newest-first and stop at the
                  first already-known aweme_id (or --per-blogger-limit, whichever comes first);
                  new videos are inserted with status='discovered'.
  2. transcribe   every status='discovered' video is downloaded+transcribed via
                  fetch_transcript.process_url() — the same subtitle/ASR/OCR pipeline used by
                  fetch_transcript.py, not reimplemented here. Success -> status='transcribed'.
  3. summarize    every status='transcribed' video's .txt is sent to summarize.py's local LLM
                  call. Success -> status='summarized', with the summary stored in videos.summary.

Ends by writing a same-run digest (only the videos this run actually summarized) grouped by
category to videos/digest/<date>.md.

Usage:
    uv run daily_scan.py
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import db
import list_douyin_user_videos
import subtitle_ocr
import summarize
import transcribe
from download_douyin import DEFAULT_COOKIE_FILE, DEFAULT_OUTPUT_DIR, ensure_cookie_file
from fetch_transcript import process_url

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_PER_BLOGGER_LIMIT = 5


def to_stored_path(path: Path) -> str:
    """Store paths relative to the project root when possible — an absolute path like
    /Users/alwin/Documents/mycodes/qwen3-asr-local/videos/douyin123.txt is noise in the DB
    and breaks if the project is ever moved/cloned elsewhere."""
    try:
        return str(path.resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def resolve_stored_path(stored: str) -> Path:
    path = Path(stored)
    return path if path.is_absolute() else PROJECT_DIR / path


def discover_new_videos(conn, cookies, *, proxy: str | None, per_blogger_limit: int, request_delay: float) -> int:
    bloggers = db.list_bloggers(conn)
    print(f"[扫描] {len(bloggers)} 位博主")
    total_new = 0
    for blogger in bloggers:
        sec_uid = blogger["sec_uid"]
        new_count = 0
        try:
            for aweme in list_douyin_user_videos.iter_user_videos(sec_uid, cookies, proxy=proxy, request_delay=request_delay):
                aweme_id = aweme.get("aweme_id")
                if not aweme_id:
                    continue
                if db.video_known(conn, aweme_id):
                    # newest-first pagination: everything older than a known video is
                    # already known too, no need to keep paging this blogger.
                    break
                db.insert_discovered_video(
                    conn,
                    aweme_id=aweme_id,
                    sec_uid=sec_uid,
                    nickname=blogger["nickname"],
                    title=aweme.get("desc"),
                    published_at=str(aweme.get("create_time") or ""),
                    video_url=f"https://www.douyin.com/video/{aweme_id}",
                )
                new_count += 1
                total_new += 1
                if per_blogger_limit and new_count >= per_blogger_limit:
                    break
        except Exception as error:
            print(f"  [{blogger['nickname']}] error: 扫描失败: {error}", file=sys.stderr)
        db.mark_scanned(conn, sec_uid)
        if new_count:
            print(f"  [{blogger['nickname']}] 新发现 {new_count} 条")
        time.sleep(request_delay)
    return total_new


def transcribe_pending(
    conn, cookie_file: Path, output_dir: Path, *,
    model_name: str, get_model, chunk_duration: float, ocr: bool, request_delay: float, limit: int = 0,
) -> None:
    pending = db.videos_by_status(conn, "discovered")
    if limit:
        pending = pending[:limit]
    print(f"[转写] 待处理 {len(pending)} 条" + (f"（--max-videos 限制为 {limit}）" if limit else ""))
    for row in pending:
        aweme_id, video_url = row["aweme_id"], row["video_url"]
        print(f"  {aweme_id} {video_url}")
        try:
            process_url(
                video_url, cookie_file, output_dir, get_model,
                model_name=model_name, language=None, system_prompt=None,
                replacements=[], chunk_duration=chunk_duration, verbose=False,
                overwrite=False, ocr=ocr,
                ocr_frame_interval=subtitle_ocr.DEFAULT_FRAME_INTERVAL,
                ocr_diff_threshold=subtitle_ocr.DEFAULT_DIFF_THRESHOLD,
                ocr_server_port=subtitle_ocr.DEFAULT_SERVER_PORT,
                ocr_model=subtitle_ocr.DEFAULT_OCR_MODEL,
                diagnostics_dir=None,
            )
        except Exception as error:
            print(f"    error: {error}", file=sys.stderr)
            db.mark_error(conn, aweme_id, error=str(error))
            continue
        # Both naming and the subtitle-vs-ASR split are deterministic from process_url()'s own
        # behavior (OUTPUT_TEMPLATE, and only the ASR path downloads+keeps an .mp4).
        txt_name = f"douyin{aweme_id}.txt"
        source = "asr" if (output_dir / f"douyin{aweme_id}.mp4").exists() else "subtitle"
        db.mark_transcribed(conn, aweme_id, txt_path=to_stored_path(output_dir / txt_name), transcript_source=source)
        time.sleep(request_delay)


def write_summary_file(output_dir: Path, aweme_id: str, summary: str) -> str:
    path = output_dir / f"douyin{aweme_id}.summary.txt"
    path.write_text(summary.strip() + "\n", encoding="utf-8")
    return to_stored_path(path)


def summarize_pending(conn, output_dir: Path, *, base_url: str, api_key: str, model: str, limit: int = 0) -> list[dict[str, Any]]:
    pending = db.videos_by_status(conn, "transcribed")
    if limit:
        pending = pending[:limit]
    print(f"[提炼] 待处理 {len(pending)} 条（模型: {model}）" + (f"（--max-videos 限制为 {limit}）" if limit else ""))
    bloggers = {row["sec_uid"]: row for row in db.list_bloggers(conn)}
    summarized: list[dict[str, Any]] = []
    for row in pending:
        aweme_id = row["aweme_id"]
        txt_path = resolve_stored_path(row["txt_path"]) if row["txt_path"] else None
        if not txt_path or not txt_path.exists():
            db.mark_error(conn, aweme_id, error=f"转写文件缺失: {txt_path}")
            continue
        blogger = bloggers.get(row["sec_uid"])
        if blogger is None:
            db.mark_error(conn, aweme_id, error=f"未知 sec_uid: {row['sec_uid']}")
            continue
        text = txt_path.read_text(encoding="utf-8")
        if not text.strip():
            # transcribe.py leaves a segment with no detected speech empty rather than
            # inventing content for it (see AGENTS.md) — nothing to summarize here.
            placeholder = "（未识别到语音内容，无法提炼）"
            summary_path = write_summary_file(output_dir, aweme_id, placeholder)
            db.mark_summarized(conn, aweme_id, summary=placeholder, summary_path=summary_path)
            print(f"  {aweme_id} 跳过（转写为空）")
            continue
        try:
            summary = summarize.summarize_transcript(
                text, nickname=blogger["nickname"], category=blogger["category"],
                model=model, base_url=base_url, api_key=api_key,
            )
        except Exception as error:
            print(f"  {aweme_id} error: 提炼失败: {error}", file=sys.stderr)
            db.mark_error(conn, aweme_id, error=str(error))
            continue
        summary_path = write_summary_file(output_dir, aweme_id, summary)
        db.mark_summarized(conn, aweme_id, summary=summary, summary_path=summary_path)
        print(f"  {aweme_id} 完成")
        summarized.append({
            "aweme_id": aweme_id, "title": row["title"], "video_url": row["video_url"],
            "nickname": blogger["nickname"], "category": blogger["category"], "summary": summary,
        })
    return summarized


def write_digest(entries: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not entries:
        return None
    by_category: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_category.setdefault(entry["category"], []).append(entry)

    today = date.today().isoformat()
    lines = [f"# {today} 关注博主更新摘要\n"]
    for category, items in sorted(by_category.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"## {category}（{len(items)}）\n")
        for item in items:
            title = (item["title"] or "").strip() or "(无标题)"
            lines.append(f"### {item['nickname']} — {title}")
            lines.append(f"[{item['video_url']}]({item['video_url']})\n")
            lines.append(item["summary"])
            lines.append("")
    digest_dir = output_dir / "digest"
    digest_dir.mkdir(parents=True, exist_ok=True)
    digest_path = digest_dir / f"{today}.md"
    digest_path.write_text("\n".join(lines), encoding="utf-8")
    return digest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-host", default=db.DEFAULT_DB_CONFIG["host"])
    parser.add_argument("--db-port", type=int, default=db.DEFAULT_DB_CONFIG["port"])
    parser.add_argument("--db-user", default=db.DEFAULT_DB_CONFIG["user"])
    parser.add_argument("--db-password", default=db.DEFAULT_DB_CONFIG["password"])
    parser.add_argument("--db-name", default=db.DEFAULT_DB_CONFIG["database"])
    parser.add_argument("--cookies", type=Path, default=DEFAULT_COOKIE_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--proxy", default=list_douyin_user_videos.DEFAULT_PROXY, help=f"抖音请求用的 HTTP(S) 代理（默认 {list_douyin_user_videos.DEFAULT_PROXY}；传空字符串禁用）")
    parser.add_argument("--per-blogger-limit", type=int, default=DEFAULT_PER_BLOGGER_LIMIT, help=f"每位博主每次最多新增处理的视频数（默认 {DEFAULT_PER_BLOGGER_LIMIT}，避免首次接入时把整个历史一次性抓完）")
    parser.add_argument("--request-delay", type=float, default=5.0, help="抖音请求之间的等待秒数（默认 5，避免触发频率限制）")
    parser.add_argument("--model", default=transcribe.DEFAULT_MODEL, help="无平台字幕时使用的 Qwen3-ASR 模型")
    parser.add_argument("--chunk-duration", type=float, default=1200.0)
    parser.add_argument("--no-ocr", dest="ocr", action="store_false", help="关闭无字幕视频的画面烧录字幕 OCR 校正（默认开启）")
    parser.set_defaults(ocr=True)
    parser.add_argument("--llm-base-url", default=summarize.DEFAULT_BASE_URL)
    parser.add_argument("--llm-api-key", default=summarize.DEFAULT_API_KEY)
    parser.add_argument("--llm-model", default=None, help="留空则从 --llm-base-url 的 /v1/models 自动选择第一个非 ASR/OCR 模型")
    parser.add_argument("--max-videos", type=int, default=0, help="本次运行最多转写/提炼的视频数（默认 0 表示不限，处理完全部待处理项）")
    parser.add_argument("--skip-scan", action="store_true")
    parser.add_argument("--skip-transcribe", action="store_true")
    parser.add_argument("--skip-summarize", action="store_true")
    args = parser.parse_args()
    if args.per_blogger_limit < 0:
        parser.error("--per-blogger-limit must be >= 0")
    if args.request_delay < 0:
        parser.error("--request-delay must be >= 0")
    return args


def main() -> int:
    args = parse_args()
    cookie_file = ensure_cookie_file(args.cookies.expanduser().resolve())
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    proxy = args.proxy or None

    conn = db.connect(host=args.db_host, port=args.db_port, user=args.db_user, password=args.db_password, database=args.db_name)
    if not db.list_bloggers(conn):
        print("watchlist 为空，请先运行 seed_bloggers.py", file=sys.stderr)
        return 2

    if not args.skip_scan:
        cookies = list_douyin_user_videos.load_cookies(cookie_file)
        total_new = discover_new_videos(conn, cookies, proxy=proxy, per_blogger_limit=args.per_blogger_limit, request_delay=args.request_delay)
        print(f"共发现 {total_new} 条新视频\n")

    if not args.skip_transcribe:
        loaded_model: list[Any] = [None]

        def get_model() -> Any:
            if loaded_model[0] is None:
                print(f"Loading {args.model} with MLX/Metal…")
                loaded_model[0] = transcribe.load_asr_model(args.model)
            return loaded_model[0]

        transcribe_pending(
            conn, cookie_file, output_dir,
            model_name=args.model, get_model=get_model,
            chunk_duration=args.chunk_duration, ocr=args.ocr, request_delay=args.request_delay,
            limit=args.max_videos,
        )
        print()

    digest_path = None
    if not args.skip_summarize:
        llm_model = args.llm_model or summarize.pick_default_model(args.llm_base_url, args.llm_api_key)
        summarized = summarize_pending(conn, output_dir, base_url=args.llm_base_url, api_key=args.llm_api_key, model=llm_model, limit=args.max_videos)
        digest_path = write_digest(summarized, output_dir)

    conn.close()
    if digest_path:
        print(f"\n今日摘要 → {digest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
