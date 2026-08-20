# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Platform

Apple Silicon only — the ASR path is locked to MLX/Metal (no CUDA, PyTorch, or vLLM). Default
model is `mlx-community/Qwen3-ASR-1.7B-bf16` (BF16, not 8-bit — a deliberate quality-first
choice for this machine, not the default to "optimize" away). Prefer `./project_env.sh sync` /
`./project_env.sh run qwen3-asr ...` over bare `uv`: the wrapper pins `UV_CACHE_DIR`,
`UV_PYTHON_INSTALL_DIR`, and `PYTHONPYCACHEPREFIX` so the managed Python, packages, and caches
all stay inside the repo (`.python/`, `.venv/`, `.cache/`); the `UV_CACHE_DIR=.cache/uv uv run
...` form below only pins the cache dir, not the Python install dir. Model weights are the
deliberate exception — Qwen/MLX-VLM and PP-OCR use their own default Hugging Face / PaddleX
caches, not the project-local one, since they're meant to be reused across projects.

## Commands

```bash
UV_CACHE_DIR=.cache/uv uv sync
UV_CACHE_DIR=.cache/uv uv run qwen3-asr --help
UV_CACHE_DIR=.cache/uv uv run qwen3-asr
```

There is no automated test suite. Check changes with `python3 -m py_compile
src/qwen3_asr_local/**/*.py` and `uv run qwen3-asr --help`; exercise a small local media file
when changing transcription/download behavior and confirm the expected same-stem `.txt` output.
`ffprobe` can validate media files.

For burned-in subtitle OCR on this host, `PaddleOCR-VL-1.5` alone (MLX-VLM BF16 backend via
`mlx-vlm-server`) is the default, not native PaddlePaddle (compatibility fallback only): a
same-image, warm 30-run benchmark measured 1.604s/image with MLX-VLM vs 8.065s with native
PaddlePaddle (~5x faster) — keep model precision and benchmark input identical when repeating
this comparison. A PP-OCRv6-fast-path-with-PaddleOCR-VL-escalation design was evaluated and
rejected: on real dense-text frames PP-OCRv6 took ~16s/frame (per-line detection scales with
text-region count) vs PaddleOCR-VL's ~2.6s/frame (warm) — don't reintroduce PP-OCRv6 without
new data overturning that.

## Architecture

Real installable package (`src/` layout), three console-script entry points in `pyproject.toml`'s
`[project.scripts]`: `qwen3-asr` (`watchlist.daily_scan:main`, the daily incremental run over
currently-watched bloggers), `qwen3-asr-backfill` (`watchlist.fetch_blogger:main`, one watched
blogger's entire history), and `qwen3-asr-video` (`watchlist.fetch_video:main`, an ad-hoc single
video from any uploader). All three reuse `daily_scan.py`'s stage functions
(`transcribe_pending`/`summarize_pending`/`push_pending`) rather than reimplementing them — every
other module exposes plain functions with no CLI of their own. Each entry point takes **no
arguments at all besides `--help`** — every run always executes its full pipeline in order, no
stage-skip or count-limit flags (there used to be several on `qwen3-asr`; they were removed
because each stage's own query already only touches videos still in the state it handles, so a
failed run resumes at the right point on its own next time without needing to be told what to
skip).

```
src/qwen3_asr_local/
├── config.py       # single config source (plain constants; ASR_OCR_ENABLED is the one env-overridable exception)
├── asr/
│   ├── transcribe.py       # ASR + OCR fusion, called by fetch_transcript.process_url()
│   └── subtitle_ocr.py     # burned-in subtitle OCR engine (called by transcribe.py)
├── douyin/
│   ├── cookies.py          # shared Cookie-Editor JSON loader
│   ├── download.py         # yt-dlp video/subtitle download, called by fetch_transcript.py
│   ├── list_user_videos.py # pure-HTTP creator video listing, called by daily_scan.py
│   ├── list_following.py   # pure-HTTP following-list lookup, called by seed_bloggers.py
│   └── fetch_transcript.py # process_url(): subtitle-or-ASR per video, called by daily_scan.py
└── watchlist/
    ├── db.py                # MySQL storage (video_digest database)
    ├── seed_bloggers.py     # watchlist refresh, called by daily_scan.py
    ├── summarize.py         # local-LLM transcript summarization
    ├── wechat_push.py       # per-video full-content push via gowechat_bot's goapi
    ├── daily_scan.py        # `qwen3-asr` — weekly incremental entry point + shared pipeline stages
    ├── fetch_blogger.py     # `qwen3-asr-backfill` — one watchlisted blogger's entire history
    └── fetch_video.py       # `qwen3-asr-video` — ad-hoc single video, any uploader
```

`src/qwen3_asr_local/config.py` is the single source for every machine-level default (Douyin
proxy/cookie path, MySQL credentials, local LLM endpoint, WeChat push target, ASR OCR toggle) —
plain constants, no env-var override, since this tool only ever runs on the author's own machine
and these values never actually vary; change one by editing it there. The one exception is
`ASR_OCR_ENABLED`, a debug toggle meant to be flipped per shell session (`export
ASR_OCR_ENABLED=false`) rather than by editing the file, so it stays `os.environ.get()`-backed.
Config under `config/` splits into two files with opposite read/write direction —
never a JSON file (the one exception anywhere in the repo is `credentials/douyin_cookie.json`,
a fixed third-party Cookie-Editor export format, not project-authored config). `watchlist_exclude.yaml`
is **runtime input, human-written**: a flat blocklist, each entry an `{ id, nickname }` keyed by
sec_uid — seed_bloggers.py reads it every run to decide who to skip. `watchlist_all.yaml` is
**runtime output, human-read-only**: the complete live following list (also `{ id, nickname }`
per entry, unfiltered), overwritten in full every run by seed_bloggers.py so there's somewhere
to look up a blogger's sec_uid when deciding what to add to the exclude file — nothing in the
pipeline ever reads this file back. There is no allowlist/category config: watchlist membership
itself is derived fresh from the live Douyin following list on every run, not hand-maintained —
see below.

**The watchlist pipeline** (`watchlist/db.py` + `seed_bloggers.py` + `summarize.py` +
`wechat_push.py` + `daily_scan.py`) runs five stages in order, always: **seed** syncs MySQL's
`video_digest.bloggers` table to the live following list via `seed_bloggers.seed_bloggers()` —
every currently-followed account is upserted except sec_uids listed in
`config/watchlist_exclude.yaml`; the function returns that run's active `sec_uid` set, and also
overwrites `config/watchlist_all.yaml` with the full unfiltered live list as a side effect (see
above). Because membership is recomputed from the live list instead of read from a
hand-maintained allowlist, an account unfollowed in the Douyin app (or newly added to the
exclude file) simply isn't in that returned set and stops being scanned starting the very next
run — no manual edit needed; its `bloggers`/`videos` DB rows from earlier runs are left in place
(never deleted). **scan** pages
each of that run's active bloggers newest-first via `list_user_videos.iter_user_videos()`
(`daily_scan.discover_new_videos()`), stopping early at whichever comes first: an already-known
`aweme_id`, a video published before this week's cutoff (`db.start_of_week()` — it could never
pass `week_digest_entries()`'s `published_at` filter below anyway, so downloading/transcribing
it would be wasted work), or `DEFAULT_PER_BLOGGER_LIMIT` (20). **transcribe** processes each
`discovered` video via `fetch_transcript.process_url()`. **summarize** sends each `transcribed`
video's `.txt` to `summarize.py`'s local-LLM call — there is no per-category focus config; the
LLM itself judges the transcript's content nature (finance, medical, current affairs, tools,
etc.) and adapts what it extracts accordingly, per the domain-specific guidance folded into
`summarize.SYSTEM_PROMPT` (e.g. a medical disclaimer, no investment-advice endorsement, no
personal political stance). A video whose transcript is empty (no speech detected — `transcribe.py`
leaves such a segment empty rather than inventing content) is skipped outright: `status='error'`
instead of `'summarized'`, so it's never sent to the LLM and never pushed. The digest/push step that
follows is scope-decoupled from whichever run did the summarizing:
`daily_scan.week_digest_entries()` queries every `status='summarized'` video whose Douyin
publish date (`published_at`, Unix seconds — not when it was discovered/summarized, so a
blogger's first-ever scan doesn't surface its back-catalog as "this week's" content) falls on or
after `db.start_of_week()` (Monday 00:00), pushed or not, and rewrites
`videos/digest/<week-start-date>.md` **in full** on every run — one file per calendar week, not
per day, so it always reflects the week's current complete picture. **push** takes just the
still-`pushed_at IS NULL` subset of that same snapshot and pushes each video individually — one
`wechat_push.push_video()` call per video, its full summary content (never a one-line gist, and
never a pointer back to the digest file: WeChat/phone and the digest file/PC are independent
surfaces), split across multiple messages only if that single video's content alone exceeds
`MAX_MESSAGE_CHARS` rather than truncated. Each call talks to a separate already-running service
(`gowechat_bot`'s `weixinbot goapi -d`, `POST 127.0.0.1:8765/api/send`) — only on confirmed
delivery does `db.mark_pushed()` set that video's `pushed_at`, so a failed push (goapi down,
session expired) retries automatically next run instead of being silently lost, and one video's
push failure never blocks or hides another's; it never fails the run itself. Push progress is
tracked at the message-batch level, not just per video (`videos.pushed_batches`): a video whose
content is split into several messages and fails partway through only resends the batches after
whichever ones a previous run already confirmed delivered, rather than resending — and
duplicating in the user's WeChat — everything from batch one. Every run unconditionally
tees stdout/stderr to a timestamped `logs/scan_<timestamp>.log`, with a top-level `[FATAL]`
handler so a crash weeks from now still leaves a traceback to debug from — no flag to skip this.
Full state machine: `videos.status`: `discovered` → `transcribed` → `summarized`, or `error`
(not retried automatically); `videos.pushed_at` is an orthogonal NULL/timestamp flag on top of
`status='summarized'`, and `videos.pushed_batches` is a finer-grained counter alongside it
tracking how many of that video's WeChat message batches are confirmed delivered so far.

Facts that aren't obvious from reading any single file in isolation:

- **No browser or signature reverse-engineering is needed for Douyin's web APIs.** The
  user-post-list and aweme-detail endpoints only enforce `a_bogus`/`x-secsdk-web-signature`
  when those params are present-but-invalid; omitting them entirely and sending only real
  login cookies (`credentials/douyin_cookie.json`) is accepted. Verified with real browser
  captures under `.claude/skills/parameter-empirical/` (ground truth:
  `request-nodriver/douyin_user_probe7.json`, gitignored). Don't reintroduce a
  Playwright/nodriver runtime dependency to "fix" this — it isn't broken.
- **The post-list API mixes videos with photo-gallery ("图集") posts.** Galleries have no
  playable video, and the detail endpoint returns `aweme_detail: null` for them; yt-dlp's
  `DouyinIE` surfaces that as a misleading "Fresh cookies are needed" error that looks like an
  auth/rate-limit failure but isn't. `list_user_videos.iter_user_videos()` filters these out by
  checking for a non-empty `images` field. If that error reappears, check whether the aweme item
  is actually a gallery before assuming cookies are stale.
- **The unsigned detail endpoint does separately rate-limit under rapid consecutive calls**
  from the same cookie session. `daily_scan.py`'s `DEFAULT_REQUEST_DELAY` (5s, a module
  constant — not a CLI flag, since this never actually varies per invocation on this
  single-user local tool) paces calls into `fetch_transcript.process_url()`, applied only after
  a call that actually hit the network; `fetch_transcript.call_with_rate_limit_retry()`
  additionally retries with increasing backoff on the same "Fresh cookies" string when
  throttling still happens.
- **Idempotent reruns are network-free for already-finished videos**: `fetch_transcript.py`
  derives the video ID straight from the URL (`guess_video_id()`) and skips before calling
  yt-dlp at all when `videos/douyin<id>.txt` already exists, instead of re-probing the API just
  to discover that.
- **Text-source priority is platform subtitle > OCR of burned-in captions > Qwen3-ASR.**
  `transcribe.py`'s `fuse_asr_with_ocr()` reconciles `subtitle_ocr.py`'s burned-in-caption reads
  against the ASR transcript — OCR fusion is implemented, not merely planned. The ASR text is
  always the base and is never replaced wholesale (a whole-ASR-segment replace rule was tried
  and dropped — one decorative on-screen graphic could out-vote and overwrite an otherwise
  correct ASR transcript). Each OCR segment is instead checked in time order against the ASR
  text near its expected position (`_locate_ocr_in_asr()`): a real char->time position measured
  by a word-level forced aligner (`DEFAULT_ALIGNER_MODEL =
  mlx-community/Qwen3-ForcedAligner-0.6B-bf16`, a separate model from the ASR model) when
  alignment succeeded for that segment, else a cruder time-proportional estimate that can drift
  on long segments since speech isn't uttered at a constant chars-per-second rate. The aligner
  is loaded eagerly as soon as ASR found any speech at all (not gated on OCR having already
  found captions, since its char->time map now also decides *where* OCR samples frames — see
  below) — its one alignment pass serves both that upfront frame-targeting and this downstream
  anchor. An exact-substring hit within a wide window around that
  anchor confirms the text as-is; short of that, a sufficiently large contiguous fuzzy match
  within a tighter window is reconciled character-by-character (`_reconcile_span()`), patching
  only where the two actually disagree. An empty ASR segment (no detected speech) is left alone
  rather than filled with on-screen text. `ocr=False` disables this; a `diagnostics_dir`
  argument dumps the per-segment decision trace to `.cache/diagnostics/<stem>.json` (not a final
  artifact). Any OCR-path or forced-aligner failure (missing ffmpeg, model/server startup
  failure) degrades gracefully — aligner failure falls back to the time-proportional estimate,
  OCR failure falls back to ASR-only — rather than aborting.
- `asr/subtitle_ocr.py` samples frames via `ffmpeg`, keeps only frames whose downscaled
  grayscale thumbnail changed enough from the last kept frame (bounded by a max-skip-frames
  ceiling — an unbounded gap was observed to blind-skip a real caption change for 12s on a real
  captured clip), then runs PaddleOCR-VL-1.5 on each candidate frame, launching
  `mlx-vlm-server` itself if nothing is already serving on the configured port (reusing one
  that's already up). `extract_ocr_segments()`'s `speech_windows` argument restricts `ffmpeg`
  itself to decoding only these (start, end) ranges — widened by `DEFAULT_WINDOW_PADDING` (0.5s)
  on each side, since a real video's captions are assumed synced to its speech but not to the
  millisecond, then merged from overlaps by `_merge_windows()` — one `ffmpeg` call per window,
  via input seeking, instead of decoding the whole video and discarding frames outside the
  windows afterward; a video where ASR found no speech at all
  skips the OCR pass outright (including the `mlx-vlm-server` startup), since
  `fuse_asr_with_ocr()` would discard every hit from it regardless. `transcribe_source()` builds
  these windows on the assumption that a normal video's burned-in captions track its speech: per
  ASR segment with real text, `_sentence_windows_from_char_map()` splits the segment's own text
  into sentences at sentence-ending punctuation and looks up each sentence's real start/end time
  in the forced aligner's char->time map — one window per sentence, not one blanket window per
  (often whole-video-spanning, since `DEFAULT_CHUNK_DURATION` is 20 minutes and Douyin videos are
  almost always shorter) ASR segment. A segment the aligner has no coverage for (aligner
  disabled/failed) falls back to a single whole-segment window. Subtitle regions are selected by the layout model's own block label, not a
  fixed crop position — empirically, a full video frame lays out as one `image` block and a
  burned-in caption under/over it is labeled `figure_title` (confirmed against real footage),
  not `text`/`paragraph_title` as a static-screenshot-only assumption would suggest.
  Per-(label, text) persistence across consecutive frames is recorded as `frame_count` — the
  VLM path has no per-character confidence score, so this is the honest proxy instead.
  Block label alone isn't sufficient to isolate real captions: on reposted dashcam/security-
  camera footage, the source recorder's own on-screen telemetry (GPS coordinates, device
  serial, REC timer, remaining storage) can land in the same screen band as the burned-in
  caption and even get merged into one block sharing a subtitle-eligible label — confirmed
  against `videos/douyin7674818807734619407.mp4`, where a merged block "3.3 GB 现在我特别特别
  后悔" patched real ASR text into "3 GB". `_is_device_metadata_text()` drops any OCR block
  whose text matches a GPS-coordinate pair, a `REC HH:MM:SS` timer, a `列号:` device-serial
  prefix, or a storage size (`\d+(\.\d+)?\s*[GMT]B`) — a block is dropped whole rather than
  partially reconciled, since these patterns are never something a narrator would say aloud.
- **TXT is the only transcription artifact by design**, not an oversight — don't add JSON/SRT
  output to `transcribe.py`.
- `douyin/list_user_videos.py`'s `iter_user_videos()` pages a Douyin creator's videos via the
  pure-HTTP `aweme/v1/web/aweme/post/` API — no browser at runtime. `douyin/list_following.py`
  resolves the accounts the logged-in Douyin account follows (same cookie-only-fallback quirk;
  ground truth in `request-nodriver/douyin_self_following2.json`), called by `seed_bloggers.py`.
- `videos/` holds downloaded MP4 files, transcription/summary sidecars, and the watchlist's
  digest output. Name video files `douyin<videoID>.mp4` using only English letters and digits.
- `scripts/` holds dev-only shell tooling. `reset_daily_scan.sh` is **manual, human-run only** —
  an AI agent must never invoke it (it wipes real accumulated watchlist progress).
  `_list_daily_scan_files.py` / `_truncate_daily_scan_db.py` are internal helpers for it, not
  standalone tools.
- Don't add a new CLI flag to override a config file's path or a machine-level default that's
  never actually varied per invocation on this single-user local tool — that's what
  `config.py`/module-level `DEFAULT_*` constants are for.

## Security

Cookie JSON is sensitive. `qwen3-asr` reads it from `credentials/douyin_cookie.json`, a fixed
path hardcoded as `config.DOUYIN_COOKIE_FILE` (no CLI flag) — never print, copy, or inspect its
values in logs or reviews, and never include it (or `.cache/`, large generated media) in
commits. MySQL/local-LLM credentials in `config.py` follow the same "local dev-machine default"
pattern as the Douyin proxy address — this tool only ever runs on the author's own machine, so
these aren't secrets requiring the same handling as cookies, but still don't paste them into
anything that leaves this machine.

Any project downloaded from the internet or otherwise not created within this repository must
run only inside Docker. Do not install, build, or execute such third-party project code directly
on the host system.

## Local upstream source references

Debugging model/download internals can use the actual upstream source already cloned locally,
instead of searching online:

- MLX-Audio: `/mycodes/opensourcecodes/mlx-audio` — model loading, Qwen3-ASR inference, audio
  decoding/output (`rg -n "def generate|def load|qwen3_asr" mlx_audio`).
- yt-dlp: `/mycodes/opensourcecodes/yt-dlp` — media site download, format selection, `ffmpeg`
  integration (`rg -n "ffmpeg|format selection" yt_dlp`). Not a runtime dependency of the local
  transcription flow itself.

## Scope boundary

This repo turns Douyin videos into text for downstream consumption (e.g. information
extraction). It does not edit or assemble video — a video-editing tool (Kinocut) was researched
but not adopted; it isn't a dependency or a planned direction.
