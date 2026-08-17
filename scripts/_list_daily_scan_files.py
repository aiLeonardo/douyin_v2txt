#!/usr/bin/env python3
"""Print every local file the daily_scan.py pipeline has produced, one relative path per line.

Internal helper for scripts/reset_daily_scan.sh — not meant to be run standalone. Reads from
video_digest.videos before the caller truncates it, so the shell script knows exactly which
files under videos/ belong to this pipeline (vs. the user's own unrelated fetch_transcript.py
history) and are safe to move to .trash/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import db  # noqa: E402

conn = db.connect()
with conn.cursor() as cur:
    cur.execute("SELECT aweme_id, txt_path, summary_path FROM videos")
    rows = cur.fetchall()
conn.close()

for row in rows:
    for field in ("txt_path", "summary_path"):
        if row.get(field):
            print(row[field])
    print(f"videos/douyin{row['aweme_id']}.mp4")
