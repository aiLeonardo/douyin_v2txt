# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

## Platform

Apple Silicon only — the ASR path is locked to MLX/Metal (no CUDA, PyTorch, or vLLM). Prefer
`./project_env.sh sync` / `./project_env.sh run <script> ...` over bare `uv`: the wrapper pins
`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, and `PYTHONPYCACHEPREFIX` so the managed Python,
packages, and caches all stay inside the repo (`.python/`, `.venv/`, `.cache/`); the
`UV_CACHE_DIR=.cache/uv uv run ...` form shown in AGENTS.md only pins the cache dir, not the
Python install dir. Model weights are the deliberate exception — Qwen/MLX-VLM and PP-OCR use
their own default Hugging Face / PaddleX caches, not the project-local one, since they're meant
to be reused across projects.

## Architecture: the Douyin → text pipeline

Three scripts compose into one pipeline; each is also independently runnable.

```
list_douyin_user_videos.py   creator homepage → video URLs (pure HTTP, no browser)
            │
            ▼
   fetch_transcript.py       batch orchestrator: URL file → one .txt per video
            │
            ├─ platform subtitle exists → download subtitle track only, convert to text
            └─ no subtitle              → download_douyin.py's video path → transcribe.py ASR
```

Facts that aren't obvious from reading any single file in isolation:

- **No browser or signature reverse-engineering is needed for Douyin's web APIs.** The
  user-post-list and aweme-detail endpoints only enforce `a_bogus`/`x-secsdk-web-signature`
  when those params are present-but-invalid; omitting them entirely and sending only real
  login cookies (`credentials/douyin_cookie.json`) is accepted. This was verified with real
  browser captures under `.claude/skills/parameter-empirical/` (ground truth:
  `request-nodriver/douyin_user_probe7.json`, gitignored). Don't reintroduce a
  Playwright/nodriver runtime dependency to "fix" this — it isn't broken.
- **The post-list API mixes videos with photo-gallery ("图集") posts.** Galleries have no
  playable video, and the detail endpoint returns `aweme_detail: null` for them; yt-dlp's
  `DouyinIE` surfaces that as a misleading "Fresh cookies are needed" error that looks like an
  auth/rate-limit failure but isn't. `list_douyin_user_videos.iter_user_videos()` filters
  these out by checking for a non-empty `images` field. If that error reappears, check
  whether the aweme item is actually a gallery before assuming cookies are stale.
- **The unsigned detail endpoint does separately rate-limit under rapid consecutive calls**
  from the same cookie session. `fetch_transcript.py` paces requests (`--request-delay`,
  default 5s, only applied after a call that actually hit the network) and retries with
  increasing backoff on the same "Fresh cookies" string via `call_with_rate_limit_retry()`.
- **Idempotent reruns are network-free for already-finished videos**: `fetch_transcript.py`
  derives the video ID straight from the URL (`guess_video_id()`) and skips before calling
  yt-dlp at all when `videos/douyin<id>.txt` already exists, instead of re-probing the API
  just to discover that.
- **Text-source priority is platform subtitle > OCR of burned-in captions > Qwen3-ASR**, but
  only the first and third are implemented. OCR fusion (`.specs/PLAN.md`) is planned, not
  built — `transcribe.py` has no vision/OCR code path yet despite `pyproject.toml` already
  locking `mlx-vlm`/`paddleocr`/`paddlepaddle` for it.
- **TXT is the only transcription artifact by design**, not an oversight — don't add
  JSON/SRT output to `transcribe.py`.
- **`videos/index.md` is generated, not hand-maintained.** `video_index.py` holds
  `videos/index.json` as the data source and rewrites `index.md` from it wholesale on every
  successful `fetch_transcript.py` completion (`video_index.upsert_entry()`). Edit
  `index.json` (or call `upsert_entry`), never patch `index.md` text directly — it will be
  clobbered on the next run.

Scope boundary: this repo turns Douyin videos into text for downstream consumption (e.g.
information extraction). It does not edit or assemble video — `.specs/kinocut-notes.md`
records a video-editing tool that was researched but not adopted; it isn't a dependency or a
planned direction.
