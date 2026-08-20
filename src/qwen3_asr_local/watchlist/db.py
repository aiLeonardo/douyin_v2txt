#!/usr/bin/env python3
"""MySQL storage for the blogger-watchlist monitor: who to watch + per-video pipeline state.

Two tables in the `video_digest` database (dedicated to this project — kept separate from
other projects' databases on the same local MySQL instance, e.g. `movie_crawl`). `bloggers` is
the watchlist (one row per followed account being monitored). `videos` tracks each discovered
video through the pipeline via `status`: `discovered` (seen in the API listing, not yet
downloaded/transcribed) -> `transcribed` (transcript .txt exists, from
transcribe.transcribe_source() or a platform subtitle) -> `summarized` (LLM summary stored).
`error` can happen from either transition and carries the failure in `error`; a video is not
retried automatically once errored.

`pushed_at` is a second, orthogonal piece of state on top of `status='summarized'`: NULL means
the digest containing this video was never confirmed delivered to WeChat (either not attempted
yet, or the last attempt failed — gowechat_bot down, session expired, etc.); a timestamp means
it was. `videos_summarized_since()` is deliberately not gated on any particular run having
produced the summary or on push status — a video summarized earlier this week but never
successfully pushed is still returned today, as long as it's within the `since` window — so
daily_scan.py can both rebuild the week's full digest file and retry a failed push
automatically on the next run instead of silently losing it.

`pushed_batches` tracks push progress at the level a video is actually sent at: one video's
content can be split into several WeChat messages, and only some of those may have been
confirmed delivered before a later batch fails. Recording just a single pushed_at flag per
video would lose that — a retry would resend every batch from scratch, duplicating the ones
already delivered. `pushed_batches` is the count of leading batches already confirmed; a retry
resumes after it instead of from zero.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pymysql
import pymysql.cursors

from ..config import MYSQL_CHARSET, MYSQL_DATABASE, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER

DEFAULT_DB_CONFIG: dict[str, Any] = {
    "host": MYSQL_HOST,
    "port": MYSQL_PORT,
    "user": MYSQL_USER,
    "password": MYSQL_PASSWORD,
    "database": MYSQL_DATABASE,
    "charset": MYSQL_CHARSET,
}

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS bloggers (
        sec_uid VARCHAR(191) PRIMARY KEY,
        nickname VARCHAR(255) NOT NULL,
        unique_id VARCHAR(191),
        added_at DATETIME NOT NULL,
        last_scanned_at DATETIME
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS videos (
        aweme_id VARCHAR(64) PRIMARY KEY,
        sec_uid VARCHAR(191) NOT NULL,
        nickname VARCHAR(255),
        title TEXT,
        published_at VARCHAR(32),
        video_url VARCHAR(255) NOT NULL,
        txt_path VARCHAR(500),
        transcript_source VARCHAR(32),
        summary MEDIUMTEXT,
        summary_path VARCHAR(500),
        status VARCHAR(32) NOT NULL DEFAULT 'discovered',
        error TEXT,
        discovered_at DATETIME NOT NULL,
        transcribed_at DATETIME,
        summarized_at DATETIME,
        pushed_at DATETIME,
        pushed_batches INT NOT NULL DEFAULT 0,
        INDEX idx_videos_sec_uid (sec_uid),
        INDEX idx_videos_status (status),
        CONSTRAINT fk_videos_sec_uid FOREIGN KEY (sec_uid) REFERENCES bloggers(sec_uid)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
]


def _ensure_column(cur, table: str, column: str, ddl: str) -> None:
    # MySQL (unlike MariaDB) has no `ADD COLUMN IF NOT EXISTS`, so check first — used for
    # columns added after some deployments already had the table without them.
    cur.execute(
        """
        SELECT COUNT(*) AS c FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND COLUMN_NAME = %s
        """,
        (table, column),
    )
    if cur.fetchone()["c"] == 0:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def _drop_column_if_exists(cur, table: str, column: str) -> None:
    # Mirrors _ensure_column()'s existence check but for the opposite direction — dropping a
    # column a pre-existing table still has from an earlier schema (e.g. bloggers.category,
    # removed when watchlist membership became fully live-list-derived instead of
    # category-scoped). A fresh CREATE TABLE never has it, so this only ever fires against a
    # deployment's already-populated table.
    cur.execute(
        """
        SELECT COUNT(*) AS c FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND COLUMN_NAME = %s
        """,
        (table, column),
    )
    if cur.fetchone()["c"] > 0:
        cur.execute(f"ALTER TABLE {table} DROP COLUMN {column}")


def _ensure_schema_migrations(cur) -> None:
    _drop_column_if_exists(cur, "bloggers", "category")
    _ensure_column(cur, "videos", "nickname", "nickname VARCHAR(255) AFTER sec_uid")
    _ensure_column(cur, "videos", "summary_path", "summary_path VARCHAR(500) AFTER summary")
    _ensure_column(cur, "videos", "pushed_at", "pushed_at DATETIME AFTER summarized_at")
    _ensure_column(cur, "videos", "pushed_batches", "pushed_batches INT NOT NULL DEFAULT 0 AFTER pushed_at")
    cur.execute("UPDATE videos v JOIN bloggers b ON v.sec_uid = b.sec_uid SET v.nickname = b.nickname WHERE v.nickname IS NULL")
    # Empty transcripts used to be marked status='summarized' with a fixed placeholder summary
    # instead of status='error'; rows written under that old behavior would otherwise still be
    # picked up by videos_summarized_since() and pushed to WeChat as if they were real content.
    cur.execute(
        "UPDATE videos SET status='error', error='转写内容为空，跳过提炼与推送', summary=NULL, summary_path=NULL "
        "WHERE status='summarized' AND summary='（未识别到语音内容，无法提炼）'"
    )


def now_dt() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def start_of_week(reference: datetime | None = None) -> datetime:
    """Monday 00:00 (UTC-naive, matching now_dt()) of the week containing `reference`
    (defaults to now) — the cutoff videos_summarized_since() uses for "this week's videos"."""
    reference = reference or now_dt()
    monday = reference - timedelta(days=reference.weekday())
    return monday.replace(hour=0, minute=0, second=0, microsecond=0)


def connect(**overrides: Any) -> pymysql.connections.Connection:
    config = {**DEFAULT_DB_CONFIG, **overrides}
    conn = pymysql.connect(cursorclass=pymysql.cursors.DictCursor, autocommit=False, **config)
    with conn.cursor() as cur:
        for statement in SCHEMA_STATEMENTS:
            cur.execute(statement)
        _ensure_schema_migrations(cur)
    conn.commit()
    return conn


def upsert_blogger(conn, *, sec_uid: str, nickname: str, unique_id: str | None) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bloggers (sec_uid, nickname, unique_id, added_at)
            VALUES (%s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE nickname=VALUES(nickname), unique_id=VALUES(unique_id)
            """,
            (sec_uid, nickname, unique_id, now_dt()),
        )
    conn.commit()


def list_bloggers(conn) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM bloggers ORDER BY nickname")
        return cur.fetchall()


def get_blogger(conn, sec_uid: str) -> dict[str, Any] | None:
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM bloggers WHERE sec_uid=%s", (sec_uid,))
        return cur.fetchone()


def mark_scanned(conn, sec_uid: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE bloggers SET last_scanned_at=%s WHERE sec_uid=%s", (now_dt(), sec_uid))
    conn.commit()


def video_known(conn, aweme_id: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM videos WHERE aweme_id=%s", (aweme_id,))
        return cur.fetchone() is not None


def get_video(conn, aweme_id: str) -> dict[str, Any] | None:
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM videos WHERE aweme_id=%s", (aweme_id,))
        return cur.fetchone()


def insert_discovered_video(conn, *, aweme_id: str, sec_uid: str, nickname: str, title: str | None, published_at: str | None, video_url: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT IGNORE INTO videos (aweme_id, sec_uid, nickname, title, published_at, video_url, status, discovered_at)
            VALUES (%s, %s, %s, %s, %s, %s, 'discovered', %s)
            """,
            (aweme_id, sec_uid, nickname, title, published_at, video_url, now_dt()),
        )
    conn.commit()


def videos_by_status(conn, status: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM videos WHERE status=%s ORDER BY discovered_at", (status,))
        return cur.fetchall()


def mark_transcribed(conn, aweme_id: str, *, txt_path: str, transcript_source: str | None) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE videos SET status='transcribed', txt_path=%s, transcript_source=%s, transcribed_at=%s WHERE aweme_id=%s",
            (txt_path, transcript_source, now_dt(), aweme_id),
        )
    conn.commit()


def mark_summarized(conn, aweme_id: str, *, summary: str, summary_path: str | None = None) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE videos SET status='summarized', summary=%s, summary_path=%s, summarized_at=%s WHERE aweme_id=%s",
            (summary, summary_path, now_dt(), aweme_id),
        )
    conn.commit()


def mark_error(conn, aweme_id: str, *, error: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE videos SET status='error', error=%s WHERE aweme_id=%s", (error, aweme_id))
    conn.commit()


def videos_summarized_since(conn, since: datetime) -> list[dict[str, Any]]:
    """Every summarized video discovered since `since`, pushed or not — the weekly digest's
    full, permanent content. Callers derive the still-needs-pushing subset by checking each
    row's `pushed_at is None` themselves, so this stays a single consistent snapshot instead
    of two queries that could disagree with each other."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM videos WHERE status='summarized' AND discovered_at >= %s ORDER BY discovered_at",
            (since,),
        )
        return cur.fetchall()


def videos_summarized_for_blogger(conn, sec_uid: str) -> list[dict[str, Any]]:
    """Every summarized video for one blogger, any publish date, pushed or not — the
    backfill entry point's push scope. Unlike videos_summarized_since(), this is not scoped to
    "this week": a full-history backfill run needs to push videos published long ago too, which
    week_digest_entries()'s published_at filter would otherwise always exclude."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM videos WHERE status='summarized' AND sec_uid=%s ORDER BY discovered_at",
            (sec_uid,),
        )
        return cur.fetchall()


def mark_pushed(conn, aweme_id: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE videos SET pushed_at=%s WHERE aweme_id=%s", (now_dt(), aweme_id))
    conn.commit()


def update_pushed_batches(conn, aweme_id: str, count: int) -> None:
    """Record how many of a video's WeChat message batches are confirmed delivered so far,
    so a retry after a later batch fails resumes after `count` instead of resending from
    batch 0 and duplicating what already went through."""
    with conn.cursor() as cur:
        cur.execute("UPDATE videos SET pushed_batches=%s WHERE aweme_id=%s", (count, aweme_id))
    conn.commit()
