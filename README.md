# Document RAG chatbot

A small FastAPI + Streamlit app that indexes uploaded documents into persistent ChromaDB and answers questions using OpenAI, Gemini, and Groq with configurable automatic fallback. Local FastEmbed embeddings mean document indexing does not depend on OpenAI credits. Each browser session gets a random session ID; uploads, retrieval, and deletion are scoped to that ID.

## Supported files

PDF (including scanned pages through Tesseract OCR), DOCX, PPTX, CSV, XLS/XLSX, HTML, TXT, Markdown, JSON, and common image formats (OCR). Other formats are rejected instead of being indexed as unreadable binary data. The default upload limit is 25 MB per file.

## Quick start (Windows)

1. Install Python 3.11 or newer.
2. Clone this repository, or use GitHub's **Code → Download ZIP** button and extract it.
3. Double-click `run_project.bat`. On first run it creates a virtual environment and `.env`, opens `.env` in Notepad, and stops.
4. Add at least one API key to `.env` (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY`), save, and double-click `run_project.bat` again.
5. Wait while dependencies install. The launcher opens separate backend and frontend windows; keep both open.
6. Open [http://localhost:8501](http://localhost:8501).

The API keys are issued by their respective providers and may require billing. Local embeddings do not need an API key, but answering questions requires at least one configured model provider. Never put real keys in `.env.example` or commit `.env`.

For OCR of scanned PDFs and images on Windows, also install Tesseract and Poppler and add them to `PATH`. This is optional for text-based PDFs and other document types. The Docker image includes both.

## Run manually

From the project root, install both requirement files, create `.env` from `.env.example` and add a provider key. Start the services in separate terminals:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip install -r frontend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

In another terminal, run `.\.venv\Scripts\python.exe -m streamlit run frontend\app.py`.

Files above 5 MB return immediately as `processing`; smaller files are indexed before the upload response. Use **Refresh list** in the sidebar to see background processing results.

`LLM_FALLBACK_ORDER=openai,gemini,groq` tries each configured provider in order and moves on after an API error or quota failure. The selected model name for each provider is configurable in `.env`. Embeddings use the local `sentence-transformers/all-MiniLM-L6-v2` FastEmbed model and download its model files on first use; no embedding API key or OpenAI embedding credit is required. After upgrading from the previous OpenAI embedding collection, re-upload documents that were already marked ready so they are indexed with the local embedding model.

## Docker

Install Docker Desktop, set at least one provider key in the root `.env` file (create it from `.env.example`), then run `docker compose up --build`. The UI is at `http://localhost:8501`; persistent index and document status are stored in the `rag_data` volume.

## API examples

Replace `SESSION_ID` with a stable random ID for the user/session. Uploads and document operations require it to keep each session's index isolated.

```bash
# Health
curl http://localhost:8000/health

# Upload one or more files (repeat -F "files=@..." as needed)
curl -X POST "http://localhost:8000/upload?session_id=SESSION_ID" \
  -F "files=@./handbook.pdf" \
  -F "files=@./notes.docx"

# List this session's documents
curl "http://localhost:8000/documents?session_id=SESSION_ID"

# Ask a question (non-streaming)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"SESSION_ID","question":"What is the vacation policy?","top_k":4,"temperature":0.2}'

# Ask and stream Server-Sent Events
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id":"SESSION_ID","question":"What is the vacation policy?","top_k":4,"temperature":0.2}'

# Delete a document from this session
curl -X DELETE "http://localhost:8000/documents/DOC_ID?session_id=SESSION_ID"

# Clear conversation memory (keeps indexed documents)
curl -X DELETE http://localhost:8000/session/SESSION_ID
```

## Chunking and retrieval

The default 800-character chunks keep passages focused without making most page-level context too fragmented. A 150-character overlap carries short definitions and sentences across chunk boundaries. `top_k=4` gives the model a few relevant passages while limiting unrelated context; adjust it in the sidebar or request body. Chunk size, overlap, and top-k can be tuned in `.env`.

Each provider receives the same instruction to answer only from retrieved text and use the exact not-found response when context is insufficient. Every answer also returns the matching file, page/sheet/slide, chunk ID, and excerpt in its Sources section.
