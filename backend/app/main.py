import json
import logging
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import BACKEND_DIR, Settings
from .models import LocalModels
from .parsing import SUPPORTED
from .schemas import Answer, DocumentInfo, Question, Status
from .service import ChatService
from .store import SAMPLES, Store

log = logging.getLogger(__name__)

# A long random id made by the browser. Whoever has it can see that workspace.
Workspace = Annotated[str, Header(alias="X-Workspace", pattern=r"^[a-f0-9-]{32,36}$")]


def create_app(settings: Settings | None = None, models: LocalModels | None = None) -> FastAPI:
    settings = settings or Settings()
    store = Store(settings.db_path)
    service = ChatService(settings, store, models)

    @asynccontextmanager
    async def lifespan(_):
        service.start()
        if not store.documents(SAMPLES):
            for path in sorted((BACKEND_DIR / "sample_docs").glob("*.md")):
                service.add_document(SAMPLES, path.name, path.read_bytes())
        yield
        service.stop()

    app = FastAPI(title="Answer Desk API", lifespan=lifespan)
    app.state.service = service

    @app.get("/api/status", response_model=Status)
    def status():
        full = service.models.ready("embed") and service.models.ready("rerank")
        return {"ai": settings.has_llm, "search": "full" if full else "light",
                "max_file_mb": settings.max_file_mb, "max_documents": settings.max_documents,
                "file_types": sorted(SUPPORTED)}

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents(workspace: Workspace):
        return [{**d, "progress": service.progress.get(d["id"], 0)} for d in store.documents(workspace)]

    @app.post("/api/documents", status_code=201)
    def upload(file: UploadFile, workspace: Workspace):
        name = Path(file.filename or "").name[:200]
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(422, "This file type is not supported.")
        if sum(not d["sample"] for d in store.documents(workspace)) >= settings.max_documents:
            raise HTTPException(409, f"You can keep {settings.max_documents} documents. Remove one first.")
        data = file.file.read(settings.max_file_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_file_mb * 1024 * 1024:
            raise HTTPException(413, f"The file is larger than {settings.max_file_mb} MB.")
        return {"id": service.add_document(workspace, name, data)}

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete(document_id: str, workspace: Workspace):
        if not service.delete(workspace, document_id):
            raise HTTPException(404, "Document not found.")

    @app.get("/api/pictures/{picture_id}")
    def picture(picture_id: str, workspace: Workspace):
        jpeg = store.picture(workspace, picture_id)
        if jpeg is None:
            raise HTTPException(404, "Picture not found.")
        return Response(jpeg, media_type="image/jpeg")

    @app.post("/api/ask", response_model=Answer)
    def ask(body: Question, workspace: Workspace):
        return service.ask(workspace, body.question, body.document_ids, [turn.model_dump() for turn in body.history])

    @app.post("/api/ask/stream")
    def ask_stream(body: Question, workspace: Workspace):
        """The same answer, but sent while it is being made. Each line is one JSON event:
        step (what happens now), text (new words, not checked yet), then done (the checked answer) or error."""
        events: queue.Queue[dict | None] = queue.Queue()

        def work():
            try:
                result = service.ask(workspace, body.question, body.document_ids, [turn.model_dump() for turn in body.history],
                                     tell=lambda kind, text: events.put({"type": kind, "text": text}))
                events.put({"type": "done", "result": Answer.model_validate(result).model_dump()})
            except Exception:
                log.exception("Could not answer a question")
                events.put({"type": "error", "text": "Something went wrong. Please try again."})
            events.put(None)

        threading.Thread(target=work, daemon=True).start()
        lines = (json.dumps(event, ensure_ascii=False) + "\n" for event in iter(events.get, None))
        return StreamingResponse(lines, media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    website = BACKEND_DIR.parent / "frontend" / "dist"
    if website.is_dir():
        app.mount("/", StaticFiles(directory=website, html=True))
    return app
