#!/usr/bin/env python3
"""Shared Cookie-Editor JSON loader used across the douyin/ subpackage."""

from __future__ import annotations

import json
from pathlib import Path


def load_cookies(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cookie_list = raw.get("cookies", []) if isinstance(raw, dict) else raw
    if not isinstance(cookie_list, list):
        raise ValueError("cookie.json 应为 Cookie-Editor 导出的数组，或含 cookies 数组的对象")
    return {c["name"]: c["value"] for c in cookie_list if isinstance(c, dict) and c.get("name")}
