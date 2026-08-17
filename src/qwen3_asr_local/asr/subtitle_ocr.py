#!/usr/bin/env python3
"""Burned-in subtitle OCR: frame sampling, change detection, and PaddleOCR-VL recognition.

Locked technical choices (see .specs/PLAN.md): single-engine PaddleOCR-VL-1.5 on the
mlx-vlm-server backend (Apple Silicon / Metal). Subtitle regions are selected by the
layout model's own block labels, not by cropping a fixed screen position, since caption
placement varies across videos (bottom bar vs. top text panel).
"""

import contextlib
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# paddlex's doc_vlm predictor warns on every single inference call because min_pixels/
# max_pixels are only implemented for its vllm-server backend, not mlx-vlm-server — this
# project's locked backend choice. The params are harmlessly dropped either way; silence
# the per-frame noise rather than the whole UserWarning category.
warnings.filterwarnings(
    "ignore",
    message=r"'mlx-vlm-server' does not support `(?:min|max)_pixels`\.",
    category=UserWarning,
    module=r"paddlex\.inference\.models\.doc_vlm\.predictor",
)

# paddle's cpp_extension helper warns once at import time if ccache is missing, in case a
# custom C++ op needs JIT compiling — this project never triggers that path (mlx-vlm-server
# backend only), so the warning is pure noise here.
warnings.filterwarnings(
    "ignore",
    message=r"No ccache found\.",
    category=UserWarning,
    module=r"paddle\.utils\.cpp_extension\.extension_utils",
)

DEFAULT_OCR_MODEL = "mlx-community/PaddleOCR-VL-1.5-bf16"
DEFAULT_SERVER_PORT = 8642
DEFAULT_FRAME_INTERVAL = 1.0
DEFAULT_DIFF_THRESHOLD = 8.0
# A whole-frame pixel diff is a weak proxy for "did the caption change": on talking-head
# footage, face/background motion can mask a real caption change for many consecutive
# sampled frames in a row (observed: a 12s blind gap on a real captioned clip, during
# which the caption almost certainly changed but the frame was never re-sampled). Bound
# the gap so a stale caption is never assumed to persist for more than a few seconds.
DEFAULT_MAX_SKIP_FRAMES = 3
SERVER_READY_TIMEOUT = 60.0

# Region labels PaddleOCR-VL's layout model may assign to burned-in caption text.
# "figure_title" was found empirically: a full video frame is laid out as one "image"
# region, and a burned-in caption bar under/over it is captioned as "figure_title" —
# confirmed against videos/douyin7665982540570278245.mp4, where the caption text
# recognized there matched the spoken audio verbatim.
SUBTITLE_LABELS = {"text", "paragraph_title", "doc_title", "header", "figure_title"}

# Dashcam/security-camera telemetry HUDs burned into some reposted footage (GPS coordinates,
# device serial, REC timer, remaining storage) can land in the same on-screen band as a real
# burned-in caption, and PaddleOCR-VL's layout model can even merge the two into a single
# text block sharing one of SUBTITLE_LABELS — confirmed against
# videos/douyin7674818807734619407.mp4, where a merged block "3.3 GB 现在我特别特别后悔"
# (bbox pinned to the frame's left edge, x1=0, unlike genuine centered caption blocks in the
# same video) patched real ASR text "全了没有？" into "3 GB". None of these patterns are
# something a narrator would ever say out loud, so a block containing any of them is dropped
# whole rather than partially reconciled — safer than trying to salvage the legitimate half.
_DEVICE_METADATA_PATTERNS = [
    re.compile(r"\d{1,3}\.\d{4,}\s+\d{1,3}\.\d{4,}"),  # GPS coordinate pair, e.g. "5.689890 30.780878"
    re.compile(r"REC\s*\d{2}:\d{2}:\d{2}"),  # dashcam recorder timer, e.g. "REC 00:10:15"
    re.compile(r"列号[:：]"),  # dashcam device serial number prefix
    re.compile(r"\d+(?:\.\d+)?\s*[GMT]B\b"),  # storage size, e.g. "3.3 GB"
]


def _is_device_metadata_text(text: str) -> bool:
    return any(pattern.search(text) for pattern in _DEVICE_METADATA_PATTERNS)


@dataclass
class OcrSegment:
    """A time range during which one on-screen text block was recognized.

    frame_count is the number of consecutive sampled frames the (label, text) pair
    was confirmed in. The VLM recognition path has no per-character confidence score,
    so this persistence count is used as the confidence signal instead of a fabricated
    probability.
    """

    start: float
    end: float
    text: str
    block_label: str
    frame_count: int


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _probe_duration(video_path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required for subtitle OCR but was not found.")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def _extract_candidate_frames(
    video_path: Path,
    frame_dir: Path,
    interval: float,
    diff_threshold: float,
    max_skip_frames: int = DEFAULT_MAX_SKIP_FRAMES,
) -> list[tuple[float, Path]]:
    """Sample frames at a fixed interval and keep only those that changed from the last kept frame."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for subtitle OCR but was not found.")

    frame_dir.mkdir(parents=True, exist_ok=True)
    pattern = frame_dir / "frame_%06d.jpg"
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
                str(video_path),
                "-vf",
                f"fps=1/{interval}",
                "-q:v",
                "2",
                str(pattern),
            ],
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"ffmpeg could not extract frames from {video_path}") from error

    from PIL import Image
    import numpy as np

    frame_paths = sorted(frame_dir.glob("frame_*.jpg"))
    candidates: list[tuple[float, Path]] = []
    previous_thumbnail = None
    skipped_since_keep = 0
    for index, frame_path in enumerate(frame_paths):
        timestamp = index * interval
        with Image.open(frame_path) as image:
            thumbnail = np.asarray(image.convert("L").resize((64, 36)), dtype=np.float32)
        changed = previous_thumbnail is None or float(np.abs(thumbnail - previous_thumbnail).mean()) >= diff_threshold
        forced = skipped_since_keep >= max_skip_frames
        if changed or forced:
            candidates.append((timestamp, frame_path))
            previous_thumbnail = thumbnail
            skipped_since_keep = 0
        else:
            skipped_since_keep += 1
            frame_path.unlink(missing_ok=True)
    return candidates


def _port_is_serving(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


@contextlib.contextmanager
def _mlx_vlm_server(model: str, port: int) -> Iterator[str]:
    """Yield an OpenAI-compatible base URL for mlx-vlm-server, launching one if none is running."""
    server_url = f"http://127.0.0.1:{port}/v1"
    if _port_is_serving(port):
        yield server_url
        return

    process = subprocess.Popen(
        [sys.executable, "-m", "mlx_vlm.server", "--model", model, "--port", str(port), "--log-level", "WARNING"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + SERVER_READY_TIMEOUT
        ready = False
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"mlx-vlm-server exited early with code {process.returncode}")
            if _port_is_serving(port):
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"mlx-vlm-server did not become ready on port {port} within {SERVER_READY_TIMEOUT:.0f}s")
        yield server_url
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def _run_ocr_on_frames(
    candidates: list[tuple[float, Path]],
    *,
    server_url: str,
    model_name: str,
) -> list[tuple[float, list[tuple[str, str]]]]:
    from paddleocr import PaddleOCRVL

    pipeline = PaddleOCRVL(
        pipeline_version="v1.5",
        vl_rec_backend="mlx-vlm-server",
        vl_rec_server_url=server_url,
        vl_rec_api_model_name=model_name,
    )
    try:
        frame_blocks: list[tuple[float, list[tuple[str, str]]]] = []
        for timestamp, frame_path in candidates:
            try:
                results = pipeline.predict(str(frame_path), temperature=0.0, repetition_penalty=1.0)
            except Exception as error:
                raise RuntimeError(f"PaddleOCR-VL inference failed on frame {frame_path}") from error
            blocks: list[tuple[str, str]] = []
            for result in results:
                for block in result["parsing_res_list"]:
                    text = block.content.strip()
                    if block.label in SUBTITLE_LABELS and text and not _is_device_metadata_text(text):
                        blocks.append((block.label, text))
            frame_blocks.append((timestamp, blocks))
        return frame_blocks
    finally:
        pipeline.close()


def _merge_segments(
    frame_blocks: list[tuple[float, list[tuple[str, str]]]],
    video_duration: float,
) -> list[OcrSegment]:
    """Turn per-frame OCR blocks into continuous segments.

    Frames between two sampled candidates were skipped because the screen didn't change,
    so a block is assumed to persist until the next sampled frame (or the video's end).
    """
    if not frame_blocks:
        return []
    boundaries = [timestamp for timestamp, _ in frame_blocks[1:]] + [video_duration]

    active: dict[tuple[str, str], dict] = {}
    finished: list[OcrSegment] = []
    for (timestamp, blocks), window_end in zip(frame_blocks, boundaries):
        current_keys = set()
        for label, text in blocks:
            key = (label, _normalize(text))
            current_keys.add(key)
            if key in active:
                active[key]["end"] = window_end
                active[key]["frame_count"] += 1
            else:
                active[key] = {
                    "start": timestamp,
                    "end": window_end,
                    "frame_count": 1,
                    "label": label,
                    "text": text,
                }
        for key in list(active):
            if key not in current_keys:
                entry = active.pop(key)
                finished.append(
                    OcrSegment(entry["start"], entry["end"], entry["text"], entry["label"], entry["frame_count"])
                )
    for entry in active.values():
        finished.append(OcrSegment(entry["start"], entry["end"], entry["text"], entry["label"], entry["frame_count"]))
    finished.sort(key=lambda segment: segment.start)
    return finished


def extract_ocr_segments(
    video_path: Path,
    *,
    cache_dir: Path,
    frame_interval: float = DEFAULT_FRAME_INTERVAL,
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
    server_port: int = DEFAULT_SERVER_PORT,
    model: str = DEFAULT_OCR_MODEL,
) -> list[OcrSegment]:
    """Run the full burned-in subtitle OCR pipeline for one video and return time-ordered segments.

    Raises RuntimeError on any failure (missing ffmpeg/ffprobe, server startup failure,
    inference error); callers should catch this and fall back to ASR-only transcription.
    """
    video_duration = _probe_duration(video_path)
    frame_dir = cache_dir / "ocr_frames" / video_path.stem
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    try:
        candidates = _extract_candidate_frames(video_path, frame_dir, frame_interval, diff_threshold)
        if not candidates:
            return []
        with _mlx_vlm_server(model, server_port) as server_url:
            frame_blocks = _run_ocr_on_frames(candidates, server_url=server_url, model_name=model)
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)
    return _merge_segments(frame_blocks, video_duration)
