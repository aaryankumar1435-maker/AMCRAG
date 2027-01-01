"""FastAPI application. Also serves the built frontend from ``frontend/dist``."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, default_settings
from app.services.document_converter import SUPPORTED_EXTENSIONS, UnsupportedDocumentError
from app.services.generator import OllamaGenerator
from app.services.knowledge_base import DocumentBusyError, KnowledgeBase
from app.services.orchestrator import QuestionAnswerer

logger = logging.getLogger(__name__)

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"

NOT_BUILT_PAGE = """<!doctype html><meta charset="utf-8"><title>AMCRAG</title>
<body style="font:16px/1.6 system-ui;max-width:36rem;margin:4rem auto;padding:0 1rem">
<h1>The frontend isn't built yet</h1>
<p>Run this once, then reload the page:</p>
<pre>cd frontend\nnpm install\nnpm run build</pre>
<p>The API is running. See <a href="/docs">/docs</a>.</p>"""


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_id: Optional[str] = Field(default=None, description="Search only this document")
    document_ids: Optional[List[str]] = Field(
        default=None, max_length=100, description="Search only these documents. Empty means all of them"
    )

    def limited_to(self) -> Optional[List[str]]:
        """Return the documents to search, or None for all of them."""
        return ([self.document_id] if self.document_id else []) + (self.document_ids or []) or None


def create_app(
    settings: Optional[Settings] = None,
    knowledge_base: Optional[KnowledgeBase] = None,
    generator: Optional[OllamaGenerator] = None,
) -> FastAPI:
    settings = settings or default_settings
    knowledge_base = knowledge_base or KnowledgeBase(settings)
    generator = generator or OllamaGenerator(settings)
    answerer = QuestionAnswerer(knowledge_base, generator, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        knowledge_base.start()
        yield
        knowledge_base.close()
        generator.close()

    app = FastAPI(title="AMCRAG", lifespan=lifespan)
    app.state.knowledge_base = knowledge_base

    def check_question(body: Question) -> str:
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Type a question first.")
        chosen = body.limited_to()
        for document_id in chosen or []:
            document = knowledge_base.get_document(document_id)
            if document is None:
                raise HTTPException(404, "That document is no longer in the library.")
            if document["status"] != "ready":
                raise HTTPException(409, "That document isn't ready yet.")
        if not chosen and not any(d["status"] == "ready" for d in knowledge_base.list_documents()):
            raise HTTPException(409, "Add a document first, and wait for it to be ready.")
        return question

    @app.get("/api/health")
    def health() -> dict:
        return {
            "search": knowledge_base.engine_status,
            "model": generator.model,
            "model_problem": generator.check(),
            "accepts": list(SUPPORTED_EXTENSIONS),
            "max_upload_mb": settings.max_upload_mb,
        }

    @app.get("/api/documents")
    def list_documents() -> list:
        return knowledge_base.list_documents()

    @app.post("/api/documents", status_code=202)
    def upload_document(file: UploadFile = File(...)) -> dict:
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"This file is larger than {settings.max_upload_mb} MB.")
        try:
            return knowledge_base.add_document(file.filename or "", data)
        except UnsupportedDocumentError as exc:
            raise HTTPException(415, str(exc)) from exc

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: str) -> dict:
        document = knowledge_base.get_document(document_id)
        if document is None:
            raise HTTPException(404, "That document isn't in the library.")
        return document

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: str) -> None:
        try:
            if not knowledge_base.delete_document(document_id):
                raise HTTPException(404, "That document isn't in the library.")
        except DocumentBusyError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/documents/{document_id}/pages/{page}")
    def page_image(document_id: str, page: int) -> FileResponse:
        path = knowledge_base.page_image(document_id, page)
        if path is None:
            raise HTTPException(404, "There is no image of that page.")
        return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/query")
    def query(body: Question) -> dict:
        """Answer a question in a single JSON response."""
        response = {"answer": ""}
        for event in answerer.answer(check_question(body), body.limited_to()):
            kind = event.pop("type")
            if kind == "token":
                response["answer"] += event["text"]
            else:
                response.update(event)
        return response

    @app.post("/api/query/stream")
    def query_stream(body: Question) -> StreamingResponse:
        """Answer a question as server-sent events, so the text appears as it is written."""
        question = check_question(body)

        def events() -> Iterator[str]:
            try:
                for event in answerer.answer(question, body.limited_to()):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception:
                logger.exception("Answering a question failed")
                message = "Something went wrong while answering. The server log has the details."
                yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    if (FRONTEND_DIST / "index.html").is_file():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    else:

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def not_built() -> str:
            return NOT_BUILT_PAGE

    return app
