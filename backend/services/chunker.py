from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings
from backend.services.loaders import LoadedPage

settings = get_settings()


def chunk_pages(pages: list[LoadedPage]) -> list[dict[str, str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks: list[dict[str, str]] = []
    for page in pages:
        if not page.text.strip():
            continue
        for item in splitter.create_documents([page.text]):
            chunks.append(
                {
                    "text": item.page_content,
                    "page": page.page,
                    "start_index": str(item.metadata.get("start_index", 0)),
                }
            )
    return chunks
