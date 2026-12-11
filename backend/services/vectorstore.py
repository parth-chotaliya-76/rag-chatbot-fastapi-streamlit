from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

from backend.services.chunker import chunk_pages
from backend.services.loaders import LoadedPage

EMBEDDING_COLLECTION = "document_chunks_minilm"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL)


class VectorStore:
    def __init__(self, persist_dir: str):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=EMBEDDING_COLLECTION,
            metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [embedding.tolist() for embedding in _embedding_model().embed(texts)]

    def index_document(
        self, doc_id: str, session_id: str, file_name: str, pages: list[LoadedPage]
    ) -> int:
        chunks = chunk_pages(pages)
        if not chunks:
            return 0

        for offset in range(0, len(chunks), 64):
            batch = chunks[offset : offset + 64]
            embeddings = self._embed([chunk["text"] for chunk in batch])
            ids = [f"{doc_id}:{offset + index}" for index in range(len(batch))]
            metadatas = [
                {
                    "doc_id": doc_id,
                    "session_id": session_id,
                    "file_name": file_name,
                    "page": chunk["page"],
                    "chunk_id": ids[index],
                    "start_index": chunk["start_index"],
                }
                for index, chunk in enumerate(batch)
            ]
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=[chunk["text"] for chunk in batch],
                metadatas=metadatas,
            )
        return len(chunks)

    def search(self, session_id: str, question: str, top_k: int) -> list[dict[str, Any]]:
        session_documents = self.collection.get(
            where={"session_id": session_id},
            limit=1,
        )
        if not session_documents.get("ids"):
            return []
        embedding = self._embed([question])[0]
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where={"session_id": session_id},
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0] if result["documents"] else []
        metadata = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []
        return [
            {
                "text": text,
                "file_name": item["file_name"],
                "page": item["page"],
                "chunk_id": item["chunk_id"],
                "distance": distances[index] if index < len(distances) else None,
            }
            for index, (text, item) in enumerate(zip(documents, metadata))
        ]

    def delete_document(self, doc_id: str, session_id: str) -> None:
        self.collection.delete(
            where={
                "$and": [
                    {"doc_id": {"$eq": doc_id}},
                    {"session_id": {"$eq": session_id}},
                ]
            }
        )
