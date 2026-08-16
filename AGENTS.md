# Repository Guidelines

## Project Structure & Module Organization

- `transcribe.py` is the local Qwen3-ASR runner. It accepts media files or directories and writes one same-stem `.txt` transcription. It also exposes `load_asr_model()` and `transcribe_source()` as reusable building blocks, so other scripts can transcribe one file without reimplementing model loading or CLI parsing. For video sources it defaults to checking the ASR transcript against `subtitle_ocr.py`'s burned-in caption OCR via `fuse_asr_with_ocr()`: the ASR text is always the base and is never replaced wholesale (a whole-ASR-segment replace rule was tried and dropped — most videos are shorter than `chunk_duration`, so mlx_audio never splits them, giving exactly one ASR segment for the entire video; a single "does OCR cover most of it" check then applied to any decorative on-screen graphic (e.g. a caption that visually accumulates more lines as the video plays) meant one such graphic could out-vote and overwrite an otherwise correct, non-repeating ASR transcript with fragments of that graphic's growing text, one repeated growing state per frame it was sampled on). Each OCR segment is instead checked in time order against the ASR text near its time-proportional expected position (`_locate_ocr_in_asr()`): an exact-substring hit within a wide window confirms the text as-is (also the safety net when the anchor drifts, e.g. a nearby near-duplicate phrase — an exact hit elsewhere in the window is stronger evidence than the closest fuzzy match); short of that, a sufficiently large contiguous fuzzy match within a tighter window around the anchor is reconciled character-by-character (`_reconcile_span()`), patching in the OCR reading only where the two actually disagree and leaving agreeing or ASR-only spans untouched; an OCR segment with no adequate match anywhere nearby (unrelated on-screen text) is skipped and that stretch of ASR text is left exactly as transcribed. An empty ASR segment (no detected speech) is left alone rather than filled with on-screen text. `--no-ocr` disables this; `--diagnostics` dumps the per-OCR-segment decision trace (`confirmed_match` / `patched` / `skipped_no_match` / `no_timing` / `no_speech_detected`) to `.cache/diagnostics/<stem>.json` (not a final artifact). Any OCR-path failure (missing ffmpeg, model/server startup failure) is caught and logged, degrading to ASR-only rather than aborting.
- `subtitle_ocr.py` is the burned-in subtitle OCR engine `transcribe.py` calls for video sources. It samples frames at a fixed interval via `ffmpeg`, keeps only frames whose downscaled grayscale thumbnail changed enough from the last kept frame (bounded by a max-skip-frames ceiling, since whole-frame motion — e.g. a talking head — is a weak proxy for "did the caption change" and an unbounded gap was observed to blind-skip a real caption change for 12s on a real captured clip), then runs PaddleOCR-VL-1.5 (single engine, `mlx-vlm-server` backend, `temperature=0` for determinism) on each candidate frame. It launches `mlx-vlm-server` itself if nothing is already serving on the configured port (default 8642), reusing one that's already up instead of spawning a duplicate. Subtitle regions are selected by the layout model's own block label, not a fixed crop position — empirically, a full video frame lays out as one `image` block and a burned-in caption under/over it is labeled `figure_title` (confirmed against real footage: the recognized caption text matched spoken audio verbatim), not `text`/`paragraph_title` as a static-screenshot-only assumption would suggest. Per-(label, text) persistence across consecutive sampled frames is recorded as `frame_count` — an honest confidence proxy, since the VLM recognition path has no per-character confidence score to report.
- `download_douyin.py` downloads a Douyin video with `yt-dlp`; it checks platform captions before downloading media.
- `fetch_transcript.py` orchestrates all four: given a URL list file, each line is first expanded via `expand_user_homepage()` — a creator homepage URL (`douyin.com/user/<sec_uid>`) resolves to its video URLs through `list_douyin_user_videos.iter_user_videos()` (capped by `--user-videos-limit`, default 10), while a video URL passes through unchanged. Each resulting video URL then downloads only the subtitle track and converts it to text when a platform subtitle exists, and falls back to downloading the video and calling `transcribe.transcribe_source()` (OCR-fused by default) only when no subtitle exists. It imports from all four scripts rather than duplicating their logic; keep it that way when any of their internals change.
- `list_douyin_user_videos.py` lists a Douyin creator's videos (id, title, and `--output` writes a URL file consumable by `fetch_transcript.py`) via the pure-HTTP `aweme/v1/web/aweme/post/` API — no browser at runtime. It relies on an empirically verified quirk: the `a_bogus`/`x-secsdk-web-signature` signing params are only enforced when present-but-invalid, so omitting them entirely falls back to cookie-only validation (mirrors yt-dlp's own `DouyinIE`, which calls the unsigned detail endpoint). Ground-truth capture that established this lives in `request-nodriver/douyin_user_probe7.json`. The list endpoint mixes videos with photo-gallery posts ("图集", identified by a non-empty `images` field); galleries have no playable video and are filtered out in `iter_user_videos()` — feeding one to the detail/download endpoints returns `aweme_detail: null` (`filter_reason: images_base`), which yt-dlp's `DouyinIE` surfaces as a misleading "Fresh cookies are needed" error.
- `videos/` holds downloaded MP4 files, transcription sidecars, and the index. Name video files `douyin<videoID>.mp4` using only English letters and digits.
- `video_index.py` maintains `videos/index.json` (data source) and regenerates `videos/index.md` (rendered view) from it. `fetch_transcript.py` calls `video_index.upsert_entry()` after every successful subtitle or ASR completion; nothing else writes these files. **`index.md` is generated — never hand-edit it**, edit `index.json` (or call `upsert_entry`) instead, since the next successful transcription overwrites `index.md` wholesale.
- `.specs/` contains repository plans and specification documents; add new planning/design documents there rather than at the repository root.
- `credentials/` is the local credential location (`credentials/douyin_cookie.json`, Cookie-Editor export format). Never commit cookies or account data.
- `pyproject.toml` and `uv.lock` define the locked Python environment. The project-local `.cache/uv/` is an ignored uv cache.

## Build, Test, and Development Commands

Use `uv` from the repository root. Keep uv's cache inside the repository when working in restricted environments:

```bash
UV_CACHE_DIR=.cache/uv uv sync
UV_CACHE_DIR=.cache/uv uv run transcribe.py videos/douyin123.mp4
UV_CACHE_DIR=.cache/uv uv run download_douyin.py 'https://v.douyin.com/...'
UV_CACHE_DIR=.cache/uv uv run fetch_transcript.py urls.txt
UV_CACHE_DIR=.cache/uv uv run list_douyin_user_videos.py 'https://www.douyin.com/user/<sec_uid>' --limit 10 --output urls.txt
```

Check lightweight script behavior with `uv run transcribe.py --help` and `python3 -m py_compile transcribe.py download_douyin.py fetch_transcript.py list_douyin_user_videos.py video_index.py subtitle_ocr.py`. Media validation can use `ffprobe`.

## Coding Style & Naming Conventions

Target Python 3.10+ and use four-space indentation, type hints for public helper signatures, `snake_case` for functions and variables, and `UPPER_CASE` for constants. Prefer `pathlib.Path` for paths and UTF-8 for text. Keep command-line output actionable and Chinese-facing messages concise. Do not add output formats to `transcribe.py`: TXT is the sole transcription artifact.

## Testing Guidelines

There is currently no automated test suite. For changes, run syntax compilation and the relevant `--help` command. Exercise a small local media file when changing transcription or download behavior; confirm the expected same-stem output — `videos/index.md`/`index.json` update themselves via `video_index.py`, don't hand-edit them.

For burned-in subtitle OCR on this Apple Silicon host, use `PaddleOCR-VL-1.5` alone (single engine) with the MLX-VLM BF16 backend (`mlx-vlm-server`) by default; native PaddlePaddle is a compatibility fallback, not the performance default. A same-image, warm 30-run benchmark measured 1.604 seconds per image with MLX-VLM versus 8.065 seconds with native PaddlePaddle (about 5.03x faster) — keep model precision and the benchmark input identical when repeating this comparison. A separate PP-OCRv6-medium-as-fast-path-with-PaddleOCR-VL-escalation design was evaluated and rejected: on real dense-text frames PP-OCRv6 took ~16s/frame (per-line detection+recognition scales with text-region count) versus PaddleOCR-VL's ~2.6s/frame (warm) via mlx-vlm-server — don't reintroduce PP-OCRv6 into this pipeline without new data overturning that.

## Commit & Pull Request Guidelines

History follows short imperative summaries (e.g. `Initial commit: ...`, `Add video download and OCR upgrade plan`); keep new commits in that style and focused on one change. Pull requests should explain behavior changes, list verification commands, identify any model/download implications, and never include cookies, `.cache/`, large generated media, or credentials.

## Security & Configuration

Cookie JSON is sensitive. Pass it via `--cookies credentials/douyin_cookie.json` (the default for `download_douyin.py`, `fetch_transcript.py`, and `list_douyin_user_videos.py`) and do not print, copy, or inspect its values in logs or reviews.

## Third-Party Project Execution

Any project downloaded from the internet or otherwise not created within this repository must run only inside Docker. Do not install, build, or execute such third-party project code directly on the host system.
