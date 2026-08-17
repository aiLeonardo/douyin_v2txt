#!/usr/bin/env python3
"""Daily watchlist scan: new videos from watched bloggers -> transcript -> LLM summary -> MySQL
-> WeChat push. One command does the whole thing end to end — `uv run qwen3-asr` — always
running the full pipeline, no stage-skipping flag: every stage's own query already only
touches videos still in the state that stage handles (e.g. transcribe only ever sees
status='discovered'), so a failed run naturally resumes at the right point on the next run
without needing to be told which stage to skip:

  0. seed         refresh `bloggers` from the live following list via seed_bloggers.seed_bloggers()
                  — an idempotent upsert, so this keeps the watchlist current on every run
                  rather than being a separate manual prerequisite. Categorization comes from
                  config/watchlist_categories.yaml (sec_uid -> category, gitignored personal
                  config); the categories actually scanned in stage 1 are further filtered by
                  config/scan_categories.yaml (see load_scan_categories()).
  1. scan         for each blogger in db.py's `bloggers` table (after the scan_categories.yaml
                  filter), page list_user_videos.iter_user_videos() newest-first and stop at the
                  first already-known aweme_id, the first video published before this week's
                  cutoff (db.start_of_week()) — it could never pass week_digest_entries()'s
                  published_at filter anyway, so there's no point downloading/transcribing it —
                  or DEFAULT_PER_BLOGGER_LIMIT, whichever comes first; new videos are inserted
                  with status='discovered'.
  2. transcribe   every status='discovered' video is downloaded+transcribed via
                  fetch_transcript.process_url() — platform subtitle when available, otherwise
                  download + Qwen3-ASR with OCR fusion. Success -> status='transcribed'.
  3. summarize    every status='transcribed' video's .txt is sent to summarize.py's local LLM
                  call, using the per-category focus instructions in config/category_focus.yaml.
                  Success -> status='summarized', with the summary stored in videos.summary.

Writes a digest grouped by category to videos/digest/<week-start-date>.md — one file per
calendar week, rewritten in full on every run so it always reflects the week's current
complete state instead of a stale per-day snapshot — then (stage 4) pushes a brief version to
WeChat via wechat_push.push_digest() — this requires gowechat_bot's `weixinbot goapi -d` to
already be running separately. Digest content is DB state, not "what this run just
summarized": week_digest_entries() picks up every status='summarized' video whose Douyin
publish date (published_at) falls on or after the start of this week (db.start_of_week()) —
not when it was discovered/summarized — pushed or not; push only sends the still
pushed_at IS NULL subset, so a push that failed on a previous run (goapi down, session
expired) gets retried automatically instead of being silently lost — each entry's pushed_at
is only set after push_digest() confirms delivery. A push failure is logged but never fails
the run — the digest file is still the source of truth, and the unpushed videos simply carry
over to the next run.

Usage:
    uv run qwen3-asr
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..asr import subtitle_ocr, transcribe
from ..config import ASR_OCR_ENABLED, DOUYIN_COOKIE_FILE, DOUYIN_OUTPUT_DIR, DOUYIN_PROXY, PROJECT_DIR
from ..douyin import list_user_videos
from ..douyin.cookies import load_cookies
from ..douyin.download import ensure_cookie_file
from ..douyin.fetch_transcript import process_url
from . import db, seed_bloggers, summarize, wechat_push

DEFAULT_PER_BLOGGER_LIMIT = 20
DEFAULT_REQUEST_DELAY = 5.0
DEFAULT_CHUNK_DURATION = 1200.0
DEFAULT_SCAN_CATEGORIES_FILE = PROJECT_DIR / "config" / "scan_categories.yaml"
LOG_DIR = PROJECT_DIR / "logs"


def load_scan_categories(path: Path) -> list[str] | None:
    """Load the "only scan these categories" allow-list. Missing file means no filter —
    scan every category present in the watchlist, so a fresh checkout doesn't hard-fail."""
    if not path.exists():
        return None
    categories = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(categories) if categories else []


class _Tee:
    """Mirror writes to multiple streams — used to send every print() both to the
    terminal (unchanged UX) and to a persistent per-run log file."""

    def __init__(self, *streams: Any) -> None:
        self._streams = streams

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


def _start_run_log() -> tuple[Path, Any, Any]:
    """Tee stdout/stderr to a timestamped file under logs/ so a run launched by hand
    (this project has no scheduler/launchd wrapper capturing output on its behalf) still
    leaves a trace to debug weeks later if it silently stops working or crashes."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"scan_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_file = log_path.open("a", encoding="utf-8")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(original_stdout, log_file)
    sys.stderr = _Tee(original_stderr, log_file)
    return log_path, original_stdout, original_stderr


def to_stored_path(path: Path) -> str:
    """Store paths relative to the project root when possible — an absolute path is noise
    in the DB (and in anything built from it, e.g. the WeChat push message) and breaks if
    the project is ever moved/cloned elsewhere."""
    try:
        return str(path.resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def resolve_stored_path(stored: str) -> Path:
    path = Path(stored)
    return path if path.is_absolute() else PROJECT_DIR / path


def discover_new_videos(
    conn, cookies, *, proxy: str | None, per_blogger_limit: int, request_delay: float,
    active_categories: list[str] | None = None,
) -> int:
    bloggers = db.list_bloggers(conn)
    if active_categories is not None:
        bloggers = [b for b in bloggers if b["category"] in active_categories]
    print(f"[扫描] {len(bloggers)} 位博主" + (f"（已按分类名单过滤为 {active_categories}）" if active_categories is not None else ""))
    week_cutoff_ts = db.start_of_week().timestamp()
    total_new = 0
    for blogger in bloggers:
        sec_uid = blogger["sec_uid"]
        new_count = 0
        try:
            for aweme in list_user_videos.iter_user_videos(sec_uid, cookies, proxy=proxy, request_delay=request_delay):
                aweme_id = aweme.get("aweme_id")
                if not aweme_id:
                    continue
                if db.video_known(conn, aweme_id):
                    # newest-first pagination: everything older than a known video is
                    # already known too, no need to keep paging this blogger.
                    break
                create_time = aweme.get("create_time")
                if create_time is not None and create_time < week_cutoff_ts:
                    # newest-first pagination: everything older than this week's cutoff
                    # is also older, and can never make it into week_digest_entries()'s
                    # published_at filter — stop here instead of downloading/transcribing
                    # a video that no downstream step will ever consume.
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
    model_name: str, get_model, get_aligner_model, chunk_duration: float, ocr: bool, request_delay: float,
) -> None:
    pending = db.videos_by_status(conn, "discovered")
    print(f"[转写] 待处理 {len(pending)} 条")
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
                get_aligner_model=get_aligner_model,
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


def summarize_pending(conn, output_dir: Path, *, base_url: str, api_key: str, model: str) -> None:
    pending = db.videos_by_status(conn, "transcribed")
    print(f"[提炼] 待处理 {len(pending)} 条（模型: {model}）")
    bloggers = {row["sec_uid"]: row for row in db.list_bloggers(conn)}
    category_focus = summarize.load_category_focus(summarize.DEFAULT_CATEGORY_FOCUS_FILE)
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
            # inventing content for it (see CLAUDE.md) — nothing to summarize here.
            placeholder = "（未识别到语音内容，无法提炼）"
            summary_path = write_summary_file(output_dir, aweme_id, placeholder)
            db.mark_summarized(conn, aweme_id, summary=placeholder, summary_path=summary_path)
            print(f"  {aweme_id} 跳过（转写为空）")
            continue
        try:
            summary = summarize.summarize_transcript(
                text, nickname=blogger["nickname"], category=blogger["category"],
                model=model, base_url=base_url, api_key=api_key, category_focus=category_focus,
            )
        except Exception as error:
            print(f"  {aweme_id} error: 提炼失败: {error}", file=sys.stderr)
            db.mark_error(conn, aweme_id, error=str(error))
            continue
        summary_path = write_summary_file(output_dir, aweme_id, summary)
        db.mark_summarized(conn, aweme_id, summary=summary, summary_path=summary_path)
        print(f"  {aweme_id} 完成")


def week_digest_entries(conn) -> list[dict[str, Any]]:
    """Every video summarized this week, pushed or not — the digest file's full, permanent
    weekly record. "This week" is scoped to the video's actual Douyin publish date
    (published_at, Unix seconds — see discover_new_videos(), always populated: verified against
    139 real scanned videos, zero empty) — without this, a blogger's first-ever scan would
    surface their existing back-catalog as "this week's" content just because it was newly
    discovered today. db.videos_summarized_since() is queried on discovered_at, which is
    always >= published_at (a video can't be discovered before it's published), so its result
    is a safe, non-excluding candidate set for the published_at filter applied here. Each
    entry carries `pushed` so callers derive the still-needs-pushing subset from this same
    snapshot instead of a second, possibly-inconsistent query."""
    week_start = db.start_of_week()
    bloggers = {row["sec_uid"]: row for row in db.list_bloggers(conn)}
    entries = []
    for row in db.videos_summarized_since(conn, since=week_start):
        published_at = datetime.fromtimestamp(int(row["published_at"]), tz=timezone.utc).replace(tzinfo=None)
        if published_at < week_start:
            continue
        entries.append({
            "aweme_id": row["aweme_id"], "title": row["title"], "video_url": row["video_url"],
            "nickname": row["nickname"], "category": bloggers[row["sec_uid"]]["category"],
            "summary": row["summary"], "pushed": row["pushed_at"] is not None,
        })
    return entries


def write_digest(entries: list[dict[str, Any]], output_dir: Path) -> Path | None:
    """One file per calendar week (named by its Monday), rewritten in full on every run so
    it always reflects the week's current complete state — not a per-day snapshot that goes
    stale the moment something changes later in the same week."""
    if not entries:
        return None
    by_category: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_category.setdefault(entry["category"], []).append(entry)

    week_start = db.start_of_week().date().isoformat()
    lines = [f"# {week_start} 本周关注博主更新摘要\n"]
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
    digest_path = digest_dir / f"{week_start}.md"
    digest_path.write_text("\n".join(lines), encoding="utf-8")
    return digest_path


def _run() -> int:
    cookie_file = ensure_cookie_file(DOUYIN_COOKIE_FILE.expanduser().resolve())
    output_dir = DOUYIN_OUTPUT_DIR.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    proxy = DOUYIN_PROXY or None

    conn = db.connect()

    try:
        seeded, total = seed_bloggers.seed_bloggers(
            conn, cookie_path=cookie_file, categories_path=seed_bloggers.DEFAULT_CATEGORIES_FILE, proxy=proxy,
        )
        print(f"[接入] 已同步监控名单 {seeded}/{total} 位博主\n")
    except FileNotFoundError as error:
        print(f"[接入] 跳过（{error}）", file=sys.stderr)

    if not db.list_bloggers(conn):
        print(f"watchlist 为空：{seed_bloggers.DEFAULT_CATEGORIES_FILE} 缺失或未命中任何博主，请检查该分类映射文件", file=sys.stderr)
        conn.close()
        return 2

    cookies = load_cookies(cookie_file)
    active_categories = load_scan_categories(DEFAULT_SCAN_CATEGORIES_FILE)
    total_new = discover_new_videos(
        conn, cookies, proxy=proxy, per_blogger_limit=DEFAULT_PER_BLOGGER_LIMIT, request_delay=DEFAULT_REQUEST_DELAY,
        active_categories=active_categories,
    )
    print(f"共发现 {total_new} 条新视频\n")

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

    transcribe_pending(
        conn, cookie_file, output_dir,
        model_name=transcribe.DEFAULT_MODEL, get_model=get_model, get_aligner_model=get_aligner_model,
        chunk_duration=DEFAULT_CHUNK_DURATION, ocr=ASR_OCR_ENABLED, request_delay=DEFAULT_REQUEST_DELAY,
    )
    print()

    llm_model = summarize.pick_default_model(summarize.DEFAULT_BASE_URL, summarize.DEFAULT_API_KEY)
    summarize_pending(
        conn, output_dir, base_url=summarize.DEFAULT_BASE_URL, api_key=summarize.DEFAULT_API_KEY, model=llm_model,
    )

    # Digest content is DB state (本周全部已提炼视频), not "what this run just summarized" —
    # every run rewrites the same weekly file in full, so it always reflects the current
    # complete picture instead of going stale the moment a later run adds to it. Push scope
    # is the still-unconfirmed subset of that same snapshot, so a push that failed last run
    # gets retried here automatically.
    entries = week_digest_entries(conn)
    digest_path = write_digest(entries, output_dir)
    pending = [entry for entry in entries if not entry["pushed"]]
    if digest_path:
        print(f"\n本周摘要（共 {len(entries)} 条，待推送 {len(pending)} 条）→ {digest_path}")
        if pending:
            if wechat_push.push_digest(pending, to_stored_path(digest_path)):
                for entry in pending:
                    db.mark_pushed(conn, entry["aweme_id"])
                print("已推送到微信")

    conn.close()
    return 0


def main() -> int:
    # 没有任何参数：全流程按规则跑，不允许跳过任一环节。machine-level 默认值（代理/凭证
    # 路径/输出目录/限流节奏/模型名等，单用户本机长期不变）直接是 config.py 里的固定常量
    # （见 CLAUDE.md「不新增 flag 去覆盖配置文件路径或机器级默认值」）。--help 之外传任何
    # 参数都会被 argparse 拒绝。
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log_path, original_stdout, original_stderr = _start_run_log()
    print(f"[开始] {datetime.now():%Y-%m-%d %H:%M:%S} → 日志 {log_path}")
    try:
        exit_code = _run()
        print(f"[结束] {datetime.now():%Y-%m-%d %H:%M:%S}，exit_code={exit_code}")
        return exit_code
    except Exception:
        # An exception here means every per-item try/except inside _run() was bypassed —
        # e.g. MySQL/network down before the first stage, a bug in glue code between
        # stages. Without this, a crash a month from now would leave zero trace anywhere
        # (no scheduler wrapper captures this run's output on its behalf).
        print("[FATAL] 运行中断，未捕获的异常：")
        print(traceback.format_exc())
        return 1
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr


if __name__ == "__main__":
    raise SystemExit(main())
