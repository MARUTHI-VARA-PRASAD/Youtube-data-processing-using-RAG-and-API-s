from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

from backend.rag_pipeline import RAGPipeline, RAGPipelineError
from backend.video_ingest import VideoIngestError, ingest_youtube_video
from config import settings

BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = BASE_DIR.parent
QAR_DIR = WORKSPACE_DIR / "QAR chatbot"
QAR_STATIC_DIR = QAR_DIR / "static"
QAR_TEMPLATES_DIR = QAR_DIR / "templates"

if str(QAR_DIR) not in sys.path:
    sys.path.insert(0, str(QAR_DIR))

load_dotenv(QAR_DIR / ".env")

try:
    from feedback import get_good_questions, save_asked_questions, save_feedback_items
    from generator import generate_question_batch

    QAR_IMPORT_ERROR = ""
except Exception as exc:
    QAR_IMPORT_ERROR = str(exc)
    generate_question_batch = None
    save_asked_questions = None
    save_feedback_items = None
    get_good_questions = None


def _greeting_reply(text: str) -> str:
    normalized = (text or "").strip().lower()
    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
    }
    if normalized in greetings:
        return (
            "Hello! I can answer questions from your YouTube transcript file.\n"
            "Ask anything about the videos, and I will return the answer with a video link and timestamp."
        )
    return ""


def _normalize_feedback_items(raw_items: Any):
    if not isinstance(raw_items, list) or not raw_items:
        return [], "No feedback items provided."

    normalized = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        question = str(raw.get("question", "")).strip()
        rating = str(raw.get("rating", "")).strip().lower()
        reason = str(raw.get("reason", "")).strip()

        if not question:
            continue
        if rating not in {"good", "bad"}:
            return [], "Each rating must be 'good' or 'bad'."

        normalized.append({"question": question, "rating": rating, "reason": reason})

    if not normalized:
        return [], "Questions are missing in feedback."

    return normalized, None


def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder="../frontend",
        static_url_path="",
        template_folder="../frontend",
    )
    pipeline = RAGPipeline()
    ingest_jobs: dict[str, dict[str, Any]] = {}
    ingest_jobs_lock = threading.Lock()

    def _set_job(job_id: str, patch: dict[str, Any]) -> None:
        with ingest_jobs_lock:
            current = ingest_jobs.get(job_id, {})
            current.update(patch)
            ingest_jobs[job_id] = current

    def _run_ingest_job(job_id: str, video_url: str, force: bool) -> None:
        nonlocal pipeline
        _set_job(
            job_id,
            {
                "status": "running",
                "message": "Ingestion started.",
                "started_at": int(time.time()),
            },
        )
        try:
            result = ingest_youtube_video(
                url=video_url,
                output_file=settings.TRANSCRIPT_DATA_FILE,
                force=force,
            )
            try:
                pipeline = RAGPipeline()
            except Exception:
                pass

            _set_job(
                job_id,
                {
                    "status": "done",
                    "message": result.message,
                    "video_id": result.video_id,
                    "output_file": result.output_file,
                    "used_fallback_transcription": result.used_fallback_transcription,
                    "finished_at": int(time.time()),
                },
            )
        except VideoIngestError as exc:
            _set_job(
                job_id,
                {
                    "status": "error",
                    "message": str(exc),
                    "finished_at": int(time.time()),
                },
            )
        except Exception as exc:
            _set_job(
                job_id,
                {
                    "status": "error",
                    "message": f"Unexpected ingest error: {exc}",
                    "finished_at": int(time.time()),
                },
            )

    @app.get("/")
    def root():
        return send_from_directory("../frontend", "index.html")

    @app.get("/ingest")
    def ingest_page():
        return send_from_directory("../frontend", "ingest.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "RAG server running"})

    @app.post("/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        history = payload.get("history") or []
        if not question:
            return jsonify({"error": "'question' is required."}), 400

        greeting = _greeting_reply(question)
        if greeting:
            return jsonify(
                {
                    "answer": greeting,
                    "page_no": [],
                    "url": [],
                    "title": [],
                    "related_urls": [],
                }
            )

        if not isinstance(history, list):
            history = []

        normalized_history = []
        for item in history[-12:]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            normalized_history.append({"role": role, "content": content})

        try:
            result = pipeline.answer(question, history=normalized_history)
        except RAGPipelineError as exc:
            return jsonify({"error": str(exc)}), 502
        except Exception as exc:
            return jsonify({"error": f"Unexpected error: {exc}"}), 500

        return jsonify(result)

    @app.post("/ingest-video")
    def ingest_video():
        payload = request.get_json(silent=True) or {}
        video_url = str(payload.get("url") or "").strip()
        force = bool(payload.get("force", False))
        if not video_url:
            return jsonify({"error": "'url' is required."}), 400

        job_id = uuid.uuid4().hex
        _set_job(
            job_id,
            {
                "status": "queued",
                "message": "Job queued.",
                "created_at": int(time.time()),
            },
        )
        thread = threading.Thread(
            target=_run_ingest_job,
            args=(job_id, video_url, force),
            daemon=True,
        )
        thread.start()
        return jsonify({"status": "queued", "job_id": job_id})

    @app.get("/ingest-video-status/<job_id>")
    def ingest_video_status(job_id: str):
        with ingest_jobs_lock:
            job = ingest_jobs.get(job_id)
        if not job:
            return jsonify({"status": "error", "message": "Job not found."}), 404
        return jsonify(job)

    @app.get("/qar")
    def qar_home():
        if not QAR_TEMPLATES_DIR.exists():
            return jsonify({"error": "QAR templates folder was not found."}), 500
        if QAR_IMPORT_ERROR:
            return jsonify({"error": f"QAR dependencies failed to load: {QAR_IMPORT_ERROR}"}), 500
        return send_from_directory(str(QAR_TEMPLATES_DIR), "index.html")

    @app.get("/qar/static/<path:filename>")
    def qar_static(filename: str):
        if not QAR_STATIC_DIR.exists():
            return jsonify({"error": "QAR static folder was not found."}), 500
        return send_from_directory(str(QAR_STATIC_DIR), filename)

    @app.post("/qar/generate")
    def qar_generate():
        if QAR_IMPORT_ERROR or not generate_question_batch or not save_asked_questions:
            return jsonify({"error": f"QAR dependencies failed to load: {QAR_IMPORT_ERROR}"}), 500

        batch_size_raw = request.form.get("batch_size", "5")
        try:
            batch_size = int(batch_size_raw)
        except (TypeError, ValueError):
            batch_size = 5
        safe_batch_size = max(1, min(batch_size, 10))

        questions = generate_question_batch(batch_size=safe_batch_size)
        save_asked_questions(questions)
        return jsonify({"questions": questions})

    @app.post("/qar/feedback")
    def qar_feedback():
        if QAR_IMPORT_ERROR or not save_feedback_items:
            return jsonify({"error": f"QAR dependencies failed to load: {QAR_IMPORT_ERROR}"}), 500

        payload = request.get_json(silent=True) or {}
        raw_items = payload.get("items", []) if isinstance(payload, dict) else []
        normalized, error_message = _normalize_feedback_items(raw_items)
        if error_message:
            return jsonify({"status": "error", "message": error_message}), 400

        save_feedback_items(normalized)
        return jsonify({"status": "saved", "count": len(normalized)})

    @app.get("/qar/good-questions")
    def qar_good_questions():
        if QAR_IMPORT_ERROR or not get_good_questions:
            return jsonify({"error": f"QAR dependencies failed to load: {QAR_IMPORT_ERROR}"}), 500

        questions = get_good_questions()
        return jsonify({"questions": questions, "count": len(questions)})

    return app


app = create_app()
