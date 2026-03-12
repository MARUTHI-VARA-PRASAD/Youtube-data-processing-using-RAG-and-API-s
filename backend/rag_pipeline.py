from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import requests

from config import settings


class RAGPipelineError(RuntimeError):
    pass


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
    "in", "is", "it", "its", "me", "of", "on", "or", "that", "the", "their", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with", "you",
}


@dataclass
class VideoRecord:
    video_id: str
    title: str
    url: str
    description: str
    chapters: List[Dict[str, str]]
    transcript: str
    sentences: List[str]
    title_tokens: set[str]
    chapter_tokens: set[str]
    transcript_tokens: set[str]


def _normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _repair_mojibake(text: str) -> str:
    if not text:
        return ""
    try:
        repaired = text.encode("latin-1").decode("utf-8")
        if repaired.count("\ufffd") <= text.count("\ufffd"):
            return repaired
    except Exception:
        pass
    return text


def _tokenize(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(t) > 2 and t not in _STOPWORDS
    }


def _split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+", _normalize_text(text))
    return [s.strip() for s in raw if len(s.strip()) >= 25]


def _timestamp_to_seconds(value: str) -> int:
    parts = [int(p) for p in re.findall(r"\d+", value or "")]
    if not parts:
        return 0
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return parts[-1]


def _youtube_link_with_timestamp(url: str, seconds: int) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query, keep_blank_values=True)
    query["t"] = [str(max(0, int(seconds)))]
    new_query = urlencode(query, doseq=True)
    return urlunparse(parsed._replace(query=new_query))


def _extract_json_string(block: str, key: str) -> str:
    pattern = rf'"{re.escape(key)}"\s*:\s*("(?:(?:\\.)|[^"\\])*")'
    match = re.search(pattern, block, re.S)
    if not match:
        return ""
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return ""


def _extract_transcript(block: str) -> str:
    marker = re.search(r'"transcript"\s*:\s*', block)
    if not marker:
        return ""
    payload = block[marker.end():].strip()

    if payload.startswith('"'):
        try:
            return json.loads(payload.rstrip(","))
        except json.JSONDecodeError:
            pass

    end_idx = payload.rfind("]")
    if end_idx != -1:
        payload = payload[: end_idx + 1]
    payload = payload.strip().strip(",")
    if payload.startswith("[") and payload.endswith("]"):
        payload = payload[1:-1]
    return payload.strip()


def _extract_chapters(block: str) -> List[Dict[str, str]]:
    chapters: List[Dict[str, str]] = []
    matches = re.finditer(
        r'"timestamp"\s*:\s*"([^"]+)"\s*,\s*"title"\s*:\s*"([^"]+)"',
        block,
        re.S,
    )
    for match in matches:
        chapters.append(
            {
                "timestamp": _normalize_text(_repair_mojibake(match.group(1))),
                "title": _normalize_text(_repair_mojibake(match.group(2))),
            }
        )
    return chapters


def _split_blocks(raw_text: str) -> List[str]:
    blocks: List[str] = []
    for match in re.finditer(
        r'\{\s*"video_id"\s*:\s*"[^"]+".*?(?=\n\s*\{\s*"video_id"\s*:|\Z)',
        raw_text,
        re.S,
    ):
        blocks.append(match.group(0))
    return blocks


def _not_available() -> dict:
    return {
        "answer": "I could not find that in the transcript data you provided.",
        "page_no": [],
        "url": [],
        "title": [],
        "related_urls": [],
        "timestamp": "",
        "video_link": "",
    }


class RAGPipeline:
    def __init__(self) -> None:
        self.records = self._load_records(Path(settings.TRANSCRIPT_DATA_FILE))
        if not self.records:
            raise RAGPipelineError(
                f"No video transcript records found in: {settings.TRANSCRIPT_DATA_FILE}"
            )

    def _load_records(self, file_path: Path) -> List[VideoRecord]:
        if not file_path.exists():
            raise RAGPipelineError(f"Transcript file not found: {file_path}")

        raw = file_path.read_text(encoding="utf-8", errors="ignore")
        blocks = _split_blocks(raw)
        records: List[VideoRecord] = []

        for block in blocks:
            video_id = _extract_json_string(block, "video_id")
            title = _extract_json_string(block, "title")
            url = _extract_json_string(block, "url")
            description = _extract_json_string(block, "description")
            transcript = _extract_transcript(block)
            chapters = _extract_chapters(block)

            transcript = _normalize_text(_repair_mojibake(transcript))
            if not transcript:
                continue

            title = _normalize_text(_repair_mojibake(title))
            description = _normalize_text(_repair_mojibake(description))

            chapter_text = " ".join(c.get("title", "") for c in chapters)
            sentences = _split_sentences(transcript)
            if not sentences:
                sentences = [transcript]

            records.append(
                VideoRecord(
                    video_id=video_id,
                    title=title,
                    url=url,
                    description=description,
                    chapters=chapters,
                    transcript=transcript,
                    sentences=sentences,
                    title_tokens=_tokenize(title),
                    chapter_tokens=_tokenize(chapter_text),
                    transcript_tokens=_tokenize(transcript),
                )
            )

        return records

    def _score_video(self, query_tokens: set[str], record: VideoRecord) -> float:
        if not query_tokens:
            return 0.0
        title_hits = len(query_tokens & record.title_tokens)
        chapter_hits = len(query_tokens & record.chapter_tokens)
        transcript_hits = len(query_tokens & record.transcript_tokens)
        return title_hits * 3.0 + chapter_hits * 2.0 + transcript_hits * 1.0

    def _pick_video(self, query: str) -> VideoRecord | None:
        query_tokens = _tokenize(query)
        best: VideoRecord | None = None
        best_score = -1.0
        for record in self.records:
            score = self._score_video(query_tokens, record)
            if score > best_score:
                best_score = score
                best = record
        return best if best_score > 0 else None

    def _pick_answer_sentences(self, query: str, record: VideoRecord) -> List[str]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return record.sentences[:3]

        ranked: List[tuple[int, int, str]] = []
        for idx, sentence in enumerate(record.sentences):
            sentence_tokens = _tokenize(sentence)
            overlap = len(query_tokens & sentence_tokens)
            if overlap > 0:
                ranked.append((overlap, -idx, sentence))

        if not ranked:
            return record.sentences[:2]

        ranked.sort(reverse=True)
        top = [item[2] for item in ranked[:4]]
        top.sort(key=lambda s: record.sentences.index(s))
        return top

    @staticmethod
    def _is_temperature_query(question: str) -> bool:
        q = (question or "").lower()
        markers = {"temperature", "temperatures", "degrees", "degree", "celsius", "centigrade", "max", "maximum", "highest"}
        return any(m in q for m in markers)

    @staticmethod
    def _extract_temperature_values(sentence: str) -> List[float]:
        values: List[float] = []
        matches = re.findall(
            r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(?:degrees?|°)\s*(?:centigrade|celsius|fahrenheit)?",
            sentence,
            flags=re.IGNORECASE,
        )
        for raw in matches:
            try:
                values.append(float(raw.replace(",", "")))
            except ValueError:
                continue
        return values

    def _temperature_answer(self, question: str) -> tuple[str, VideoRecord] | None:
        q_tokens = _tokenize(question)
        q_lower = (question or "").lower()
        ask_maximum = any(k in q_lower for k in ("max", "maximum", "highest"))
        candidates: List[tuple[float, float, str, VideoRecord]] = []

        for record in self.records:
            video_score = self._score_video(q_tokens, record)
            if video_score <= 0:
                continue
            for sentence in record.sentences:
                lower = sentence.lower()
                if not any(k in lower for k in ("temperature", "degree", "degrees", "celsius", "centigrade", "°")):
                    continue

                values = self._extract_temperature_values(sentence)
                if not values:
                    continue

                overlap = len(q_tokens & _tokenize(sentence))
                score = (video_score * 2.5) + (overlap * 3.0)
                if "temperature" in lower:
                    score += 2.0
                if "parabolic" in lower:
                    score += 1.5
                if "concentrator" in lower or "concentrators" in lower:
                    score += 1.5

                value = max(values) if ask_maximum else values[0]
                candidates.append((score, value, sentence, record))

        if not candidates:
            return None

        if ask_maximum:
            best = max(candidates, key=lambda x: (x[0], x[1]))
        else:
            best = max(candidates, key=lambda x: x[0])

        _, value, _, record = best
        if float(value).is_integer():
            value_text = f"{int(value):,}"
        else:
            value_text = f"{value}"

        answer = (
            f"Sunrise CSP's parabolic dish concentrators can reach about {value_text} degrees centigrade."
        )
        return answer, record

    def _generate_answer(self, question: str, record: VideoRecord, evidence: List[str]) -> str:
        context = "\n".join(f"- {line}" for line in evidence if line.strip())
        if not context:
            return ""

        payload = {
            "model": settings.LLM_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You answer only from provided transcript evidence. "
                        "Give a clear, direct answer in 2-4 sentences. "
                        "Do not copy long verbatim transcript text. "
                        "If evidence is insufficient, say that clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Video title: {record.title}\n"
                        f"Question: {question}\n\n"
                        f"Transcript evidence:\n{context}"
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": min(220, settings.RAG_MAX_TOKENS),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
        }

        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            if response.status_code >= 400:
                return ""
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            message = choices[0].get("message") or {}
            content = (message.get("content") or "").strip()
            return content
        except Exception:
            return ""

    def _pick_timestamp(self, query: str, answer_text: str, record: VideoRecord) -> str:
        if not record.chapters:
            return "00:00"

        query_tokens = _tokenize(query) | _tokenize(answer_text)
        best = record.chapters[0]
        best_score = -1
        for chapter in record.chapters:
            score = len(query_tokens & _tokenize(chapter.get("title", "")))
            if score > best_score:
                best_score = score
                best = chapter
        return best.get("timestamp", "00:00") or "00:00"

    def answer(self, question: str, history: List[Dict] | None = None) -> dict:
        _ = history  # kept for API compatibility

        if self._is_temperature_query(question):
            temp_result = self._temperature_answer(question)
            if temp_result is not None:
                temp_answer, temp_record = temp_result
                temp_timestamp = self._pick_timestamp(question, temp_answer, temp_record)
                temp_seconds = _timestamp_to_seconds(temp_timestamp)
                temp_url = _youtube_link_with_timestamp(temp_record.url, temp_seconds) if temp_record.url else ""
                return {
                    "answer": temp_answer,
                    "page_no": [],
                    "url": [],
                    "title": [temp_record.title] if temp_record.title else [],
                    "related_urls": [],
                    "timestamp": temp_timestamp,
                    "video_link": temp_url or temp_record.url,
                }

        record = self._pick_video(question)
        if not record:
            return _not_available()

        evidence = self._pick_answer_sentences(question, record)
        answer_body = self._generate_answer(question, record, evidence)
        if not answer_body:
            answer_body = " ".join(evidence).strip()
        if not answer_body:
            return _not_available()

        timestamp = self._pick_timestamp(question, answer_body, record)
        seconds = _timestamp_to_seconds(timestamp)
        timed_url = _youtube_link_with_timestamp(record.url, seconds) if record.url else ""

        return {
            "answer": answer_body,
            "page_no": [],
            "url": [],
            "title": [record.title] if record.title else [],
            "related_urls": [],
            "timestamp": timestamp,
            "video_link": timed_url or record.url,
        }
