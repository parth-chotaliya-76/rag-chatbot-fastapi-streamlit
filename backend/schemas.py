from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=8000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)


class Source(BaseModel):
    file_name: str
    page: str
    chunk_id: str
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


class UploadedDocument(BaseModel):
    doc_id: str
    file_name: str
    status: str
    chunk_count: int
    error: str | None = None


class UploadResponse(BaseModel):
    documents: list[UploadedDocument]


class DocumentListResponse(BaseModel):
    documents: list[UploadedDocument]
