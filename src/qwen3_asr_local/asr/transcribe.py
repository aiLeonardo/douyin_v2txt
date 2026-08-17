#!/usr/bin/env python3
"""Transcribe local audio/video with Qwen3-ASR via MLX-Audio, with burned-in subtitle OCR
correction layered on top for video sources. load_asr_model()/transcribe_source() are called
by fetch_transcript.process_url() and daily_scan.py; not a standalone CLI.
"""

import difflib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import subtitle_ocr
from ..config import PROJECT_DIR

DEFAULT_MODEL = "mlx-community/Qwen3-ASR-1.7B-bf16"
VIDEO_EXTENSIONS = {".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}
DEFAULT_CACHE_DIR = PROJECT_DIR / ".cache"

# An OCR segment must place at least this many characters in one contiguous run inside
# the ASR text before it's trusted as "the same content, possibly misheard" rather than
# unrelated on-screen text (e.g. a decorative graphic) that happens to share a few chars.
OCR_MIN_MATCH_CHARS = 4
# ...and that contiguous run must cover at least this fraction of the OCR text itself.
OCR_MATCH_COVERAGE_THRESHOLD = 0.5
# If the characters replaced across an entire reconciled span add up to this many or
# more, the span is treated as unrelated on-screen text (e.g. a UI breadcrumb or noisy
# OCR misread) rather than a misheard word, and the original ASR text is kept for the
# whole span instead. Summed across the span rather than per-opcode-run, because difflib
# can chop one large mismatch into several individually-small 'replace' runs that would
# each pass a per-run cap while still reconstructing something unrelated once rejoined.
OCR_MAX_PATCH_RUN_CHARS = 6
# Characters that mark on-screen UI chrome (command-palette prompts like "> /workflows",
# breadcrumbs, bullets) rather than anything a narrator would actually say out loud. A
# replace run introducing any of these is rejected even when short, since burned-in
# *speech* captions never legitimately contain them.
_OCR_UI_SYMBOLS = frozenset("<>/\\|{}[]~^·")


def result_to_dict(result: Any, source: Path, model: str, elapsed: float) -> dict[str, Any]:
    """Create a stable, serializable transcription record from MLX-Audio output."""
    segments = [dict(segment) for segment in getattr(result, "segments", [])]
    return {
        "source": str(source),
        "model": model,
        "text": result.text,
        "language": getattr(result, "language", None),
        "segments": segments,
        "elapsed_seconds": round(elapsed, 3),
        "metrics": {
            key: getattr(result, key)
            for key in ("prompt_tokens", "generation_tokens", "total_tokens", "total_time", "prompt_tps", "generation_tps")
            if hasattr(result, key)
        },
    }


def write_output(record: dict[str, Any], stem: Path) -> Path:
    """Write the sole transcription artifact: plain UTF-8 text."""
    destination = stem.with_suffix(".txt")
    destination.write_text(record["text"].strip() + "\n", encoding="utf-8")
    return destination


@contextmanager
def audio_input(source: Path) -> Iterator[Path]:
    """Yield an audio file MLX-Audio can decode, extracting video audio if needed."""
    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        yield source
        return

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to transcribe video files but was not found.")

    with tempfile.NamedTemporaryFile(prefix="qwen3-asr-", suffix=".wav", delete=False) as file:
        audio_path = Path(file.name)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(audio_path),
            ],
            check=True,
        )
        yield audio_path
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"ffmpeg could not extract audio from {source}") from error
    finally:
        audio_path.unlink(missing_ok=True)


def apply_replacements(record: dict[str, Any], replacements: list[tuple[str, str]]) -> None:
    """Apply exact corrections to transcript text and segment records."""
    for source, target in replacements:
        record["text"] = record["text"].replace(source, target)
        for segment in record["segments"]:
            if "text" in segment:
                segment["text"] = str(segment["text"]).replace(source, target)


def _normalized_text(text: str) -> str:
    return " ".join(text.split())


def _overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _locate_ocr_in_asr(asr_text: str, ocr_text: str, anchor: int) -> tuple[int, int] | None:
    """Find where ocr_text most plausibly sits inside asr_text, searching around anchor.

    Returns the (start, end) span in asr_text to reconcile against, or None if ocr_text
    has no sufficiently large, contiguous match nearby — meaning it's unrelated on-screen
    text (e.g. a decorative graphic), not a caption of the same speech ASR transcribed.

    The anchor is only a proportional time-to-character estimate (there's no word-level
    ASR alignment to work from), so it can drift from the true position — enough, on a
    long single-chunk transcript, to land closer to an unrelated but superficially similar
    phrase than to the real match a bit further away. An exact substring hit is unambiguous
    evidence of the right spot regardless of distance from the anchor (and is a safe,
    no-op confirmation either way), so it's tried first over a wide net; the tight,
    anchor-centered fuzzy search is reserved for finding genuine mismatches to patch, where
    searching too far afield risks "correcting" ASR text against an unrelated moment.
    """
    exact_radius = max(len(ocr_text) * 20, 500)
    exact_start = max(0, anchor - exact_radius)
    exact_end = min(len(asr_text), anchor + len(ocr_text) + exact_radius)
    exact_window = asr_text[exact_start:exact_end]
    exact_index = exact_window.find(ocr_text)
    if exact_index != -1:
        span_start = exact_start + exact_index
        return span_start, span_start + len(ocr_text)

    radius = max(len(ocr_text) * 3, 30)
    win_start = max(0, anchor - radius)
    win_end = min(len(asr_text), anchor + len(ocr_text) + radius)
    window = asr_text[win_start:win_end]

    match = difflib.SequenceMatcher(None, window, ocr_text, autojunk=False).find_longest_match(
        0, len(window), 0, len(ocr_text)
    )
    if match.size < OCR_MIN_MATCH_CHARS or match.size / len(ocr_text) < OCR_MATCH_COVERAGE_THRESHOLD:
        return None

    span_start = win_start + max(0, match.a - match.b)
    span_end = min(len(asr_text), span_start + len(ocr_text))
    return span_start, span_end


def _reconcile_span(asr_span: str, ocr_text: str) -> tuple[str, bool]:
    """Patch only the characters where asr_span and ocr_text actually disagree.

    Equal runs and ASR-only runs (extra words OCR simply didn't catch) are kept verbatim;
    only 'replace' runs — the same position holding different text on each side, i.e. a
    plausible misheard word — are overwritten with the OCR reading. Two guards keep this
    from misfiring on unrelated on-screen text (UI breadcrumbs, command-palette hints,
    noisy OCR misreads) that happened to align next to a real match: if the total replaced
    length across the whole span reaches OCR_MAX_PATCH_RUN_CHARS, the original ASR text is
    kept for the entire span (a genuine misheard word differs by only a few characters,
    not by a whole clause — and difflib can chop one large mismatch into several
    individually-small runs that would each pass a per-run cap while still reconstructing
    something unrelated once rejoined, so the cap applies to the sum, not each run); and a
    run introducing any _OCR_UI_SYMBOLS character is rejected regardless of length, since
    a spoken caption never legitimately contains command-prompt/bullet chrome. OCR-only
    runs (words never spoken, e.g. leftover graphic text after alignment) are dropped
    rather than inserted — this pass corrects existing text, it doesn't add new content.
    """
    opcodes = difflib.SequenceMatcher(None, asr_span, ocr_text, autojunk=False).get_opcodes()
    total_replaced = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in opcodes if tag == "replace")
    if total_replaced >= OCR_MAX_PATCH_RUN_CHARS:
        return asr_span, False

    pieces = []
    changed = False
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal" or tag == "delete":
            pieces.append(asr_span[i1:i2])
        elif tag == "replace" and not (_OCR_UI_SYMBOLS & set(ocr_text[j1:j2])):
            pieces.append(ocr_text[j1:j2])
            changed = True
        elif tag == "replace":
            pieces.append(asr_span[i1:i2])
        # "insert" (OCR-only content) is dropped.
    return "".join(pieces), changed


def fuse_asr_with_ocr(
    record: dict[str, Any],
    ocr_segments: list[subtitle_ocr.OcrSegment],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Use burned-in subtitles to check the ASR transcript, patching only verified errors.

    The ASR transcript is the base text throughout — OCR never replaces a whole segment.
    Each OCR segment is checked in chronological order against the ASR text near its
    time-proportional expected position; a sufficiently large, contiguous textual match
    confirms it corresponds to the same speech, and only the characters where the two
    disagree at that spot are patched in from OCR. An OCR segment with no such match
    (unrelated on-screen text — captions of other speech, decorative graphics) is skipped
    and the ASR text there is left untouched, exactly as it was transcribed.
    """
    segments = record["segments"]

    # Assign each OCR segment to the single ASR segment it overlaps most, rather than to
    # every ASR segment it overlaps at all — a caption that straddles an ASR chunk boundary
    # would otherwise be checked against both segments and could patch both.
    assigned_ocr: dict[int, list[subtitle_ocr.OcrSegment]] = {index: [] for index in range(len(segments))}
    for ocr in ocr_segments:
        best_index, best_overlap = None, 0.0
        for index, segment in enumerate(segments):
            start, end = segment.get("start"), segment.get("end")
            if start is None or end is None or end <= start:
                continue
            overlap = _overlap_seconds(start, end, ocr.start, ocr.end)
            if overlap > best_overlap:
                best_index, best_overlap = index, overlap
        if best_index is not None:
            assigned_ocr[best_index].append(ocr)

    diagnostics: list[dict[str, Any]] = []
    changed_any = False
    for index, segment in enumerate(segments):
        start = segment.get("start")
        end = segment.get("end")
        asr_text = str(segment.get("text", ""))
        if start is None or end is None or end <= start:
            diagnostics.append({"start": start, "end": end, "action": "no_timing"})
            continue
        if not _normalized_text(asr_text):
            # OCR text here is on-screen content, not a missed caption of speech ASR
            # never detected — nothing to verify against, so it stays out of the transcript.
            diagnostics.append({"start": start, "end": end, "action": "no_speech_detected"})
            continue

        duration = end - start
        text_len = len(asr_text)
        segment_changed = False
        for ocr in sorted(assigned_ocr[index], key=lambda o: o.start):
            ocr_text = _normalized_text(ocr.text)
            entry = {
                "ocr_start": ocr.start, "ocr_end": ocr.end,
                "ocr_text": ocr_text, "frame_count": ocr.frame_count,
            }
            if not ocr_text:
                continue

            center_time = (max(ocr.start, start) + min(ocr.end, end)) / 2
            anchor = int((center_time - start) / duration * text_len)
            span = _locate_ocr_in_asr(asr_text, ocr_text, anchor)
            if span is None:
                entry["action"] = "skipped_no_match"
                diagnostics.append(entry)
                continue

            span_start, span_end = span
            new_span, span_changed = _reconcile_span(asr_text[span_start:span_end], ocr_text)
            if span_changed:
                entry["action"] = "patched"
                entry["before"] = asr_text[span_start:span_end]
                entry["after"] = new_span
                asr_text = asr_text[:span_start] + new_span + asr_text[span_end:]
                text_len = len(asr_text)
                segment_changed = True
            else:
                entry["action"] = "confirmed_match"
            diagnostics.append(entry)

        if segment_changed:
            segment["text"] = asr_text
            changed_any = True

    if changed_any:
        record["text"] = " ".join(segment["text"] for segment in record["segments"] if segment.get("text"))
    return record, diagnostics


def write_diagnostics(diagnostics_dir: Path, source: Path, entries: list[dict[str, Any]]) -> Path:
    """Write the per-segment ASR/OCR fusion trace for review or threshold tuning (not a final artifact)."""
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    destination = diagnostics_dir / f"{source.stem}.json"
    destination.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def load_asr_model(model_name: str) -> Any:
    """Load an MLX-Audio STT model, deferring the heavy import until needed."""
    from mlx_audio.stt import load

    return load(model_name)


def transcribe_source(
    model: Any,
    source: Path,
    *,
    model_name: str,
    language: str | None,
    chunk_duration: float,
    system_prompt: str | None,
    verbose: bool,
    ocr: bool = True,
    ocr_frame_interval: float = subtitle_ocr.DEFAULT_FRAME_INTERVAL,
    ocr_diff_threshold: float = subtitle_ocr.DEFAULT_DIFF_THRESHOLD,
    ocr_server_port: int = subtitle_ocr.DEFAULT_SERVER_PORT,
    ocr_model: str = subtitle_ocr.DEFAULT_OCR_MODEL,
    cache_dir: Path | None = None,
    diagnostics_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Qwen3-ASR on one audio/video file and return a transcription record.

    For video sources, also runs burned-in subtitle OCR (unless ocr=False or it fails) and
    overlays it onto conflicting ASR segments per fuse_asr_with_ocr(); OCR failure never
    aborts transcription, it just leaves the ASR-only result in place.
    """
    started = time.perf_counter()
    with audio_input(source) as model_input:
        result = model.generate(
            str(model_input),
            language=language,
            chunk_duration=chunk_duration,
            verbose=verbose,
            system_prompt=system_prompt,
        )
    elapsed = time.perf_counter() - started
    record = result_to_dict(result, source, model_name, elapsed)

    if ocr and source.suffix.lower() in VIDEO_EXTENSIONS:
        try:
            ocr_segments = subtitle_ocr.extract_ocr_segments(
                source,
                cache_dir=cache_dir or DEFAULT_CACHE_DIR,
                frame_interval=ocr_frame_interval,
                diff_threshold=ocr_diff_threshold,
                server_port=ocr_server_port,
                model=ocr_model,
            )
        except RuntimeError as error:
            print(f"  画面字幕 OCR 跳过（{error}），保留纯 ASR 结果。", file=sys.stderr)
            ocr_segments = []
        if ocr_segments:
            record, diagnostics = fuse_asr_with_ocr(record, ocr_segments)
            if diagnostics_dir is not None:
                write_diagnostics(diagnostics_dir, source, diagnostics)

    return record
