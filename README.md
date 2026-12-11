# Document RAG chatbot

A small FastAPI + Streamlit app that indexes uploaded documents into persistent ChromaDB and answers questions using OpenAI, Gemini, and Groq with configurable automatic fallback. Local FastEmbed embeddings mean document indexing does not depend on OpenAI credits. Each browser session gets a random session ID; uploads, retrieval, and deletion are scoped to that ID.

## Supported files

PDF (including scanned pages through Tesseract OCR), DOCX, PPTX, CSV, XLS/XLSX, HTML, TXT, Markdown, JSON, and common image formats (OCR). Other formats are rejected instead of being indexed as unreadable binary data. The default upload limit is 25 MB per file.

## Run locally

1. Use Python 3.11 or newer.
2. Install backend dependencies: `pip install -r backend/requirements.txt`
3. Install frontend dependencies: `pip install -r frontend/requirements.txt`
4. Copy `.env.example` to `.env`, then add at least one valid provider key: `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY`. Set multiple keys to enable fallback.
5. For OCR on Windows, install Tesseract and Poppler and put their executables on `PATH`. The Docker image includes both.
6. From the project root, start the backend: `uvicorn backend.main:app --reload`
7. In another terminal, start the UI: `streamlit run frontend/app.py`

Open `http://localhost:8501`. Files above 5 MB return immediately as `processing`; smaller files are indexed before the upload response. Use **Refresh list** in the sidebar to see background processing results.

On Windows, run `run_project.bat` from the extracted project folder. On its first run it creates `.venv` and `.env`; add an API key to `.env` and run the batch file again. It installs the requirements and opens separate backend and frontend terminal windows.

`LLM_FALLBACK_ORDER=openai,gemini,groq` tries each configured provider in order and moves on after an API error or quota failure. The selected model name for each provider is configurable in `.env`. Embeddings use the local `sentence-transformers/all-MiniLM-L6-v2` FastEmbed model and download its model files on first use; no embedding API key or OpenAI embedding credit is required. After upgrading from the previous OpenAI embedding collection, re-upload documents that were already marked ready so they are indexed with the local embedding model.

## Docker

Set one or more provider keys in the environment (or a root `.env` file), then run `docker compose up --build`. The UI is at `http://localhost:8501`; persistent index and document status are stored in the `rag_data` volume.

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
