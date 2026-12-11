import json
import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from backend.config import get_settings
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentListResponse,
    UploadedDocument,
    UploadResponse,
)
from backend.services.document_store import DocumentStore
from backend.services.loaders import SUPPORTED_EXTENSIONS, load_document
from backend.services.rag_chain import (
    NO_ANSWER,
    clear_session_memory,
    generate_answer,
    get_session_memory,
    rewrite_question,
    save_session_turn,
    stream_answer,
)
from backend.services.vectorstore import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()
BACKGROUND_UPLOAD_THRESHOLD_BYTES = 5 * 1024 * 1024


def _stores(request: Request) -> tuple[DocumentStore, VectorStore]:
    return request.app.state.document_store, request.app.state.vector_store


def process_document(
    doc_id: str,
    session_id: str,
    file_name: str,
    path: str,
    document_store: DocumentStore,
    vector_store: VectorStore,
) -> None:
    try:
        if document_store.get_document(doc_id, session_id) is None:
            return
        pages = load_document(Path(path))
        chunk_count = vector_store.index_document(
            doc_id=doc_id,
            session_id=session_id,
            file_name=file_name,
            pages=pages,
        )
        if chunk_count == 0:
            raise ValueError("No readable text was found in the document.")
        if document_store.get_document(doc_id, session_id) is None:
            vector_store.delete_document(doc_id, session_id)
            return
        document_store.update_status(doc_id, "ready", chunk_count=chunk_count)
        logger.info("Indexed %s (%s chunks)", file_name, chunk_count)
    except Exception as exc:
        logger.exception("Could not process uploaded document %s", file_name)
        try:
            vector_store.delete_document(doc_id, session_id)
        except Exception:
            logger.exception("Could not remove partial vectors for %s", file_name)
        document_store.update_status(doc_id, "failed", error=str(exc)[:500])
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove temporary upload %s", path)


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_documents(
    request: Request,
    background_tasks: BackgroundTasks,
    session_id: str = Query(min_length=1, max_length=128),
    files: list[UploadFile] = File(...),
) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one file.")

    document_store, vector_store = _stores(request)
    upload_dir = Path(settings.data_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[str, str, str, int]] = []
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    try:
        for upload in files:
            original_name = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
            suffix = Path(original_name).suffix.lower()
            if not original_name or suffix not in SUPPORTED_EXTENSIONS:
                supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported file type. Supported extensions: {supported}",
                )

            doc_id = str(uuid.uuid4())
            target = upload_dir / f"{doc_id}{suffix}"
            staged.append((doc_id, original_name, str(target), 0))
            total = 0
            with target.open("wb") as output:
                while True:
                    block = await upload.read(1024 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{original_name} exceeds the {settings.max_upload_size_mb} MB limit.",
                        )
                    output.write(block)
            if total == 0:
                raise HTTPException(status_code=400, detail=f"{original_name} is empty.")
            staged[-1] = (doc_id, original_name, str(target), total)
    except Exception:
        for _, _, path, _ in staged:
            Path(path).unlink(missing_ok=True)
        raise
    finally:
        for upload in files:
            await upload.close()

    records: list[UploadedDocument] = []
    for doc_id, file_name, path, size in staged:
        document_store.create_document(doc_id, session_id, file_name)
        task_args = (doc_id, session_id, file_name, path, document_store, vector_store)
        if size > BACKGROUND_UPLOAD_THRESHOLD_BYTES:
            background_tasks.add_task(process_document, *task_args)
            records.append(
                UploadedDocument(
                    doc_id=doc_id, file_name=file_name, status="processing", chunk_count=0
                )
            )
        else:
            await run_in_threadpool(process_document, *task_args)
            record = document_store.get_document_record(doc_id, session_id)
            if record is not None:
                records.append(record)
    return UploadResponse(documents=records)


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    _, vector_store = _stores(request)
    top_k = min(body.top_k or settings.default_top_k, settings.max_top_k)
    try:
        history = get_session_memory(body.session_id)
        standalone_question = await rewrite_question(body.question, history)
        matches = await run_in_threadpool(
            vector_store.search, body.session_id, standalone_question, top_k
        )
        if not matches:
            answer, sources = NO_ANSWER, []
        else:
            answer, sources = await generate_answer(
                question=standalone_question,
                original_question=body.question,
                matches=matches,
                temperature=body.temperature,
            )
        save_session_turn(body.session_id, body.question, answer)
        return ChatResponse(answer=answer, sources=sources)
    except Exception as exc:
        logger.exception("Chat request failed for session %s", body.session_id)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    _, vector_store = _stores(request)
    top_k = min(body.top_k or settings.default_top_k, settings.max_top_k)

    async def events():
        try:
            history = get_session_memory(body.session_id)
            standalone_question = await rewrite_question(body.question, history)
            matches = await run_in_threadpool(
                vector_store.search, body.session_id, standalone_question, top_k
            )
            if not matches:
                answer = NO_ANSWER
                sources: list[dict[str, Any]] = []
                yield _sse({"type": "token", "token": answer})
            else:
                pieces: list[str] = []
                sources = []
                async for item in stream_answer(
                    question=standalone_question,
                    original_question=body.question,
                    matches=matches,
                    temperature=body.temperature,
                ):
                    if item["type"] == "token":
                        pieces.append(item["token"])
                        yield _sse(item)
                    elif item["type"] == "sources":
                        sources = item["sources"]
                answer = "".join(pieces)
            save_session_turn(body.session_id, body.question, answer)
            yield _sse({"type": "sources", "sources": sources})
            yield _sse({"type": "done"})
        except Exception as exc:
            logger.exception("Streaming chat failed for session %s", body.session_id)
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    request: Request,
    session_id: str = Query(min_length=1, max_length=128),
) -> DocumentListResponse:
    document_store, _ = _stores(request)
    return DocumentListResponse(documents=document_store.list_documents(session_id))


@router.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: str,
    request: Request,
    session_id: str = Query(min_length=1, max_length=128),
) -> dict[str, str]:
    document_store, vector_store = _stores(request)
    document = document_store.get_document(doc_id, session_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    vector_store.delete_document(doc_id, session_id)
    document_store.delete_document(doc_id, session_id)
    return {"message": "Document deleted."}


@router.delete("/session/{session_id}")
async def clear_session(session_id: str) -> dict[str, str]:
    clear_session_memory(session_id)
    return {"message": "Chat memory cleared."}


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}