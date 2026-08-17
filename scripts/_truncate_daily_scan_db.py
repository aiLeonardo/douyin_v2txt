#!/usr/bin/env python3
"""Truncate video_digest.videos and .bloggers. Internal helper for scripts/reset_daily_scan.sh —
not meant to be run standalone. Re-seed the watchlist afterward with seed_bloggers.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import db  # noqa: E402

conn = db.connect()
with conn.cursor() as cur:
    # videos.sec_uid has an FK into bloggers(sec_uid); InnoDB refuses to TRUNCATE a table
    # referenced by an FK regardless of row content, so drop the check for this one transaction.
    cur.execute("SET FOREIGN_KEY_CHECKS=0")
    cur.execute("TRUNCATE TABLE videos")
    cur.execute("TRUNCATE TABLE bloggers")
    cur.execute("SET FOREIGN_KEY_CHECKS=1")
conn.commit()
conn.close()
print("已清空 video_digest.videos / video_digest.bloggers")
