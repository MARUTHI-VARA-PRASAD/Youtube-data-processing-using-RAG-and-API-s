from __future__ import annotations

import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

import requests


class VideoIngestError(RuntimeError):
    pass


@dataclass
class IngestResult:
    status: str
    message: str
    video_id: str
    output_file: str
    used_fallback_transcription: bool


def extract_existing_video_data(url: str) -> Dict[str, Any]:
    """
    Extract only existing metadata, chapters, and transcript/captions.
    No audio download, no transcription fallback, no chapter generation.
    """
    clean_url = (url or "").strip()
    if not clean_url:
        raise VideoIngestError("URL is required.")

    video_id = _extract_video_id(clean_url)
    if not video_id:
        raise VideoIngestError("Could not extract video_id from URL.")

    info = _fetch_video_info(clean_url)
    title = str(info.get("title") or "").strip()
    description = str(info.get("description") or "").strip()
    canonical_url = str(info.get("webpage_url") or clean_url).strip()
    chapters = _parse_chapters_from_info(info)

    transcript = ""
    transcript_source = ""
    transcript_errors: List[str] = []

    try:
        candidate = _fetch_transcript_from_youtube(video_id)
        if _is_transcript_quality_ok(candidate):
            transcript = candidate
            transcript_source = "youtube_transcript_api"
        else:
            transcript_errors.append("youtube_transcript_api: low-quality transcript")
    except VideoIngestError as exc:
        transcript_errors.append(f"youtube_transcript_api: {exc}")

    if not transcript:
        try:
            candidate = _fetch_transcript_from_ytdlp_subtitles(clean_url)
            if _is_transcript_quality_ok(candidate):
                transcript = candidate
                transcript_source = "yt-dlp subtitles"
            else:
                transcript_errors.append("yt-dlp subtitles: low-quality transcript")
        except VideoIngestError as exc:
            transcript_errors.append(f"yt-dlp subtitles: {exc}")

    transcript = " ".join(str(transcript).split()) if "\n" not in transcript else transcript.strip()

    return {
        "video_id": video_id,
        "title": title,
        "url": canonical_url,
        "description": description,
        "chapters": chapters,
        "transcript": transcript,
        "has_chapters": bool(chapters),
        "has_transcript": bool(transcript),
        "transcript_source": transcript_source,
        "message": (
            "Video has both chapters and transcript."
            if chapters and transcript
            else "Video is missing chapters and/or transcript."
        ),
        "errors": transcript_errors,
    }


def _call_with_timeout(fn, timeout_seconds: int, step_name: str, *args, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=max(1, timeout_seconds))
        except FuturesTimeoutError as exc:
            raise VideoIngestError(
                f"{step_name} timed out after {timeout_seconds}s."
            ) from exc


def _extract_video_id(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""

    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if "youtu.be" in host:
        return parsed.path.strip("/").split("/")[0]

    query_id = parse_qs(parsed.query).get("v", [""])[0]
    if query_id:
        return query_id

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in {"shorts", "live"}:
        return parts[1]

    return ""


def _load_existing_video_ids(db_file: Path) -> set[str]:
    if not db_file.exists():
        return set()
    raw = db_file.read_text(encoding="utf-8", errors="ignore")
    return set(re.findall(r'"video_id"\s*:\s*"([^"]+)"', raw))


def _fetch_video_info(url: str) -> Dict[str, Any]:
    try:
        import yt_dlp
    except Exception as exc:
        raise VideoIngestError(
            "Missing dependency 'yt-dlp'. Install it with: pip install yt-dlp"
        ) from exc

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": int(os.getenv("YTDLP_SOCKET_TIMEOUT_SECONDS", "15")),
        "retries": int(os.getenv("YTDLP_RETRIES", "1")),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False) or {}


def _parse_chapters_from_info(info: Dict[str, Any]) -> List[Dict[str, str]]:
    chapters: List[Dict[str, str]] = []
    for chapter in info.get("chapters") or []:
        if not isinstance(chapter, dict):
            continue
        start = int(float(chapter.get("start_time") or 0))
        title = str(chapter.get("title") or "").strip() or "Section"
        mm = start // 60
        ss = start % 60
        chapters.append({"timestamp": f"{mm:02d}:{ss:02d}", "title": title})
    return chapters


def _format_transcript_lines(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for seg in segments:
        text = " ".join(str(seg.get("text") or "").split())
        if not text:
            continue
        start = int(float(seg.get("start") or 0))
        hh = start // 3600
        mm = (start % 3600) // 60
        ss = start % 60
        if hh > 0:
            ts = f"{hh:02d}:{mm:02d}:{ss:02d}"
        else:
            ts = f"{mm:02d}:{ss:02d}"
        lines.append(f"[{ts}] {text}")
    return "\n".join(lines).strip()


def _to_seconds(ts: str) -> int:
    parts = [int(p) for p in re.findall(r"\d+", ts or "")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0


def _to_mmss(seconds: int) -> str:
    seconds = max(0, int(seconds))
    mm = (seconds % 3600) // 60
    ss = seconds % 60
    hh = seconds // 3600
    if hh > 0:
        return f"{hh:02d}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


def _extract_timestamped_lines(transcript: str) -> List[Tuple[int, str]]:
    rows: List[Tuple[int, str]] = []
    for raw in (transcript or "").splitlines():
        line = raw.strip()
        match = re.match(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.+)$", line)
        if not match:
            continue
        sec = _to_seconds(match.group(1))
        text = " ".join(match.group(2).split())
        if text:
            rows.append((sec, text))
    return rows


def _clean_chapter_title(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip(" .,:;-")
    if len(cleaned) > 72:
        cleaned = cleaned[:72].rsplit(" ", 1)[0]
    return cleaned or "Section"


def _generate_chapters_from_transcript(transcript: str, max_chapters: int = 10) -> List[Dict[str, str]]:
    rows = _extract_timestamped_lines(transcript)
    if rows:
        start = rows[0][0]
        end = rows[-1][0]
        duration = max(1, end - start)
        target_count = max(3, min(max_chapters, duration // 120 + 1))
        step = max(1, duration // target_count)

        chapters: List[Dict[str, str]] = []
        for idx in range(target_count):
            target_sec = start + idx * step
            nearest = min(rows, key=lambda r: abs(r[0] - target_sec))
            timestamp = _to_mmss(nearest[0])
            title = _clean_chapter_title(nearest[1])
            if not chapters or chapters[-1]["timestamp"] != timestamp:
                chapters.append({"timestamp": timestamp, "title": title})
        return chapters

    text = " ".join((transcript or "").split())
    if not text:
        return []
    words = text.split()
    if len(words) < 40:
        return [{"timestamp": "00:00", "title": "Overview"}]

    wpm = 140  # rough speaking rate for generated timeline fallback
    est_duration_sec = max(60, int((len(words) / wpm) * 60))
    target_count = max(3, min(max_chapters, est_duration_sec // 120 + 1))
    chunk_words = max(25, len(words) // target_count)

    chapters: List[Dict[str, str]] = []
    for i in range(target_count):
        start_word = i * chunk_words
        if start_word >= len(words):
            break
        snippet = " ".join(words[start_word : start_word + 16])
        seconds = int((start_word / max(1, len(words))) * est_duration_sec)
        chapters.append(
            {
                "timestamp": _to_mmss(seconds),
                "title": _clean_chapter_title(snippet),
            }
        )
    return chapters


def _is_transcript_quality_ok(text: str) -> bool:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return False

    tokens = cleaned.split()
    if len(tokens) < 25:
        return False

    letters = sum(ch.isalpha() for ch in cleaned)
    ratio = letters / max(1, len(cleaned))
    if ratio < 0.2:
        return False

    alpha_tokens = [t for t in tokens if any(ch.isalpha() for ch in t)]
    if len(alpha_tokens) < max(10, len(tokens) // 4):
        return False

    unique_ratio = len(set(t.lower() for t in alpha_tokens)) / max(1, len(alpha_tokens))
    if unique_ratio < 0.1:
        return False

    return True


def _fetch_transcript_from_youtube(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except Exception as exc:
        raise VideoIngestError(
            "Missing dependency 'youtube-transcript-api'. Install it with: pip install youtube-transcript-api"
        ) from exc

    last_exc: Exception | None = None
    lang_sets = [
        ["en", "en-US", "en-GB"],
        ["hi", "en"],
        ["en", "hi", "auto"],
    ]
    for languages in lang_sets:
        try:
            segments = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
            if segments:
                return _format_transcript_lines(segments)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue

    # Fallback: fetch first available transcript track (manual or auto-generated),
    # regardless of language, then format it.
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        preferred = None
        for transcript_obj in transcript_list:
            if preferred is None:
                preferred = transcript_obj
            if getattr(transcript_obj, "language_code", "").lower().startswith("en"):
                preferred = transcript_obj
                break

        if preferred is not None:
            fetched = preferred.fetch()
            # youtube-transcript-api versions may return objects or dicts
            segments = []
            for item in fetched:
                if isinstance(item, dict):
                    segments.append(item)
                else:
                    segments.append(
                        {
                            "text": getattr(item, "text", ""),
                            "start": getattr(item, "start", 0),
                        }
                    )
            if segments:
                return _format_transcript_lines(segments)
    except Exception as exc:  # noqa: BLE001
        last_exc = exc

    if last_exc:
        raise VideoIngestError(f"No YouTube captions available: {last_exc}") from last_exc
    raise VideoIngestError("No YouTube captions available.")


def _parse_vtt_to_transcript(vtt_text: str) -> str:
    lines: List[str] = []
    current_ts = ""
    for raw in (vtt_text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("WEBVTT") or line.startswith("NOTE"):
            continue
        if "-->" in line:
            start = line.split("-->", 1)[0].strip().split(".")[0]
            parts = start.split(":")
            if len(parts) == 3:
                current_ts = f"{int(parts[0]):02d}:{int(parts[1]):02d}:{int(parts[2]):02d}"
            elif len(parts) == 2:
                current_ts = f"{int(parts[0]):02d}:{int(parts[1]):02d}"
            else:
                current_ts = ""
            continue
        if line.isdigit():
            continue
        text = re.sub(r"<[^>]+>", "", line)
        text = " ".join(text.split())
        if not text:
            continue
        if current_ts:
            lines.append(f"[{current_ts}] {text}")
        else:
            lines.append(text)
    return "\n".join(lines).strip()


def _fetch_transcript_from_ytdlp_subtitles(url: str) -> str:
    try:
        import yt_dlp
    except Exception as exc:
        raise VideoIngestError(
            "Missing dependency 'yt-dlp'. Install it with: pip install yt-dlp"
        ) from exc

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": int(os.getenv("YTDLP_SOCKET_TIMEOUT_SECONDS", "15")),
        "retries": int(os.getenv("YTDLP_RETRIES", "1")),
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "en-US", "en-GB", "hi", ".*"],
        "subtitlesformat": "vtt/best",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False) or {}

    tracks = []
    subs = info.get("subtitles") or {}
    autos = info.get("automatic_captions") or {}
    for source in (subs, autos):
        for lang, items in source.items():
            for item in items or []:
                if isinstance(item, dict) and item.get("url"):
                    tracks.append((lang, item.get("ext", ""), item["url"]))

    # Prefer English VTT, then any VTT, then anything else.
    def _rank(track):
        lang, ext, _ = track
        lang = (lang or "").lower()
        ext = (ext or "").lower()
        is_en = 0 if lang.startswith("en") else 1
        is_vtt = 0 if ext == "vtt" else 1
        return (is_en, is_vtt)

    for _, _, sub_url in sorted(tracks, key=_rank)[:8]:
        try:
            resp = requests.get(sub_url, timeout=30)
            if resp.status_code >= 400:
                continue
            transcript = _parse_vtt_to_transcript(resp.text)
            if transcript:
                return transcript
        except Exception:
            continue

    raise VideoIngestError("No usable subtitle tracks found via yt-dlp.")


def _download_audio_for_transcription(url: str, out_dir: Path) -> Path:
    try:
        import yt_dlp
    except Exception as exc:
        raise VideoIngestError(
            "Missing dependency 'yt-dlp'. Install it with: pip install yt-dlp"
        ) from exc

    out_template = str(out_dir / "%(id)s.%(ext)s")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": "bestaudio/best",
        "outtmpl": out_template,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        file_path = Path(ydl.prepare_filename(info))

    if not file_path.exists():
        matches = list(out_dir.glob("*"))
        if not matches:
            raise VideoIngestError("Failed to download audio for fallback transcription.")
        file_path = matches[0]

    return file_path


def _transcribe_with_openai(audio_path: Path) -> str:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        raise VideoIngestError(
            "Fallback transcription requires OPENAI_API_KEY (or LLM_API_KEY)."
        )

    preferred_model = os.getenv("WHISPER_MODEL", "gpt-4o-mini-transcribe").strip()
    model_candidates = [preferred_model, "gpt-4o-mini-transcribe", "whisper-1"]
    # Deduplicate while preserving order.
    model_candidates = list(dict.fromkeys([m for m in model_candidates if m]))
    headers = {"Authorization": f"Bearer {api_key}"}
    request_timeout_seconds = int(os.getenv("TRANSCRIBE_REQUEST_TIMEOUT_SECONDS", "90"))
    max_total_seconds = int(os.getenv("TRANSCRIBE_MAX_TOTAL_SECONDS", "240"))
    max_attempts = int(os.getenv("TRANSCRIBE_MAX_ATTEMPTS", "4"))
    start_time = time.time()

    def _request_transcription(model: str, response_format: str):
        with audio_path.open("rb") as handle:
            files = {"file": (audio_path.name, handle, "application/octet-stream")}
            data = {
                "model": model,
                "response_format": response_format,
            }
            if response_format == "verbose_json":
                data["timestamp_granularities[]"] = "segment"
            return requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers=headers,
                files=files,
                data=data,
                timeout=request_timeout_seconds,
            )
    errors: List[str] = []
    attempt_count = 0
    for model in model_candidates:
        for response_format in ("verbose_json", "json", "text"):
            if time.time() - start_time > max_total_seconds:
                raise VideoIngestError(
                    "Fallback transcription timed out. "
                    f"Tried {attempt_count} attempts in ~{max_total_seconds}s."
                )
            if attempt_count >= max_attempts:
                raise VideoIngestError(
                    "Fallback transcription reached max attempts. "
                    f"Tried {attempt_count} attempts."
                )
            attempt_count += 1
            response = _request_transcription(model, response_format)
            if response.status_code >= 400:
                errors.append(
                    f"{model}/{response_format}: {response.status_code}"
                )
                continue

            # text format can return plain text directly
            if response_format == "text":
                text_only = " ".join(response.text.split())
                if _is_transcript_quality_ok(text_only):
                    return text_only
                errors.append(f"{model}/{response_format}: low-quality text body")
                continue

            try:
                payload = response.json()
            except Exception:
                text_only = " ".join(response.text.split())
                if _is_transcript_quality_ok(text_only):
                    return text_only
                errors.append(f"{model}/{response_format}: non-json low-quality response")
                continue

            segments = payload.get("segments") or []
            if segments:
                formatted = _format_transcript_lines(segments)
                if formatted:
                    return formatted

            # Handle provider variants: text/transcript/content keys.
            text_value = (
                payload.get("text")
                or payload.get("transcript")
                or payload.get("content")
                or ""
            )
            text_only = " ".join(str(text_value).split())
            if _is_transcript_quality_ok(text_only):
                return text_only

            errors.append(f"{model}/{response_format}: empty/low-quality payload text")

    raise VideoIngestError(
        "Transcription returned empty text for all fallback attempts. "
        f"Tried: {', '.join(errors[:8])}"
    )


def _append_record(db_file: Path, record: Dict[str, Any]) -> None:
    db_file.parent.mkdir(parents=True, exist_ok=True)
    block = json.dumps(record, ensure_ascii=False, indent=4)
    with db_file.open("a", encoding="utf-8") as file:
        if db_file.stat().st_size > 0:
            file.write("\n\n")
        file.write(block)
        file.write("\n")


def ingest_youtube_video(url: str, output_file: Path | str, force: bool = False) -> IngestResult:
    clean_url = (url or "").strip()
    if not clean_url:
        raise VideoIngestError("URL is required.")

    output_path = Path(output_file)
    step_timeout_seconds = int(os.getenv("INGEST_STEP_TIMEOUT_SECONDS", "45"))
    video_id = _extract_video_id(clean_url)
    if not video_id:
        raise VideoIngestError("Could not extract video_id from URL.")

    existing_ids = _load_existing_video_ids(output_path)
    if video_id in existing_ids and not force:
        return IngestResult(
            status="skipped",
            message=f"Video already exists in DB: {video_id}",
            video_id=video_id,
            output_file=str(output_path),
            used_fallback_transcription=False,
        )

    info = _call_with_timeout(
        _fetch_video_info,
        step_timeout_seconds,
        "Video metadata fetch",
        clean_url,
    )
    title = str(info.get("title") or "").strip()
    description = str(info.get("description") or "").strip()
    canonical_url = str(info.get("webpage_url") or clean_url).strip()
    chapters = _parse_chapters_from_info(info)

    with tempfile.TemporaryDirectory(prefix="yt_audio_") as temp_dir:
        audio_path = _call_with_timeout(
            _download_audio_for_transcription,
            step_timeout_seconds,
            "Audio download",
            clean_url,
            Path(temp_dir),
        )
        transcript = _call_with_timeout(
            _transcribe_with_openai,
            step_timeout_seconds * 4,
            "Audio transcription",
            audio_path,
        )

    transcript = " ".join(str(transcript).split()) if "\n" not in transcript else transcript.strip()
    if not transcript or not _is_transcript_quality_ok(transcript):
        raise VideoIngestError("Audio transcription failed or returned low-quality text.")

    if not chapters:
        chapters = _generate_chapters_from_transcript(transcript)

    used_fallback = True

    record = {
        "video_id": video_id,
        "title": title,
        "url": canonical_url,
        "description": description,
        "chapters": chapters,
        "transcript": transcript,
    }
    _append_record(output_path, record)

    return IngestResult(
        status="saved",
        message="Video extracted and saved successfully.",
        video_id=video_id,
        output_file=str(output_path),
        used_fallback_transcription=used_fallback,
    )
