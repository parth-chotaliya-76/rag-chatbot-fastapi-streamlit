import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
NO_ANSWER = "I couldn't find this in the uploaded documents."

st.set_page_config(page_title="Document RAG Chat", page_icon="📚", layout="wide")
st.title("📚 Document assistant")
st.caption("Ask questions grounded in your uploaded documents.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "top_k" not in st.session_state:
    st.session_state.top_k = 4
if "temperature" not in st.session_state:
    st.session_state.temperature = 0.2


def api_error(response: requests.Response) -> str:
    try:
        body = response.json()
        return str(body.get("detail", response.text))
    except ValueError:
        return response.text or f"Request failed with HTTP {response.status_code}."


def fetch_documents() -> list[dict]:
    response = requests.get(
        f"{API_URL}/documents",
        params={"session_id": st.session_state.session_id},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["documents"]


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Choose documents",
        accept_multiple_files=True,
        type=[
            "pdf", "docx", "pptx", "csv", "xlsx", "xls", "html", "htm",
            "txt", "md", "json", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp",
        ],
    )
    if st.button("Process documents", disabled=not uploads, use_container_width=True):
        files = [
            ("files", (item.name, item.getvalue(), item.type or "application/octet-stream"))
            for item in uploads
        ]
        try:
            with st.spinner("Uploading documents..."):
                response = requests.post(
                    f"{API_URL}/upload",
                    params={"session_id": st.session_state.session_id},
                    files=files,
                    timeout=120,
                )
            if not response.ok:
                st.error(api_error(response))
            else:
                st.success("Upload accepted. Processing runs in the background.")
                st.rerun()
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")

    st.subheader("Indexed files")
    if st.button("Refresh list", use_container_width=True):
        st.rerun()
    try:
        documents = fetch_documents()
        for document in documents:
            st.write(f"**{document['file_name']}**")
            if document["status"] == "ready":
                st.caption(f"Ready · {document['chunk_count']} chunks")
            elif document["status"] == "failed":
                st.caption(f"Failed: {document.get('error') or 'Unknown error'}")
            else:
                st.caption("Processing…")
            if st.button("Delete", key=f"delete-{document['doc_id']}"):
                try:
                    response = requests.delete(
                        f"{API_URL}/documents/{document['doc_id']}",
                        params={"session_id": st.session_state.session_id},
                        timeout=15,
                    )
                    if response.ok:
                        st.rerun()
                    else:
                        st.error(api_error(response))
                except requests.RequestException as exc:
                    st.error(f"Could not reach the backend: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not load documents: {exc}")

    st.divider()
    st.subheader("Answer settings")
    st.session_state.top_k = st.slider("Retrieved chunks (top-k)", 1, 10, st.session_state.top_k)
    st.session_state.temperature = st.slider(
        "Creativity (temperature)", 0.0, 1.0, st.session_state.temperature, 0.1
    )
    if st.button("Clear chat memory", use_container_width=True):
        try:
            response = requests.delete(
                f"{API_URL}/session/{st.session_state.session_id}", timeout=15
            )
            response.raise_for_status()
            st.session_state.messages = []
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Could not clear chat memory: {exc}")


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            st.markdown(
                f"**{source['file_name']}** · {source['page']} · "
                f"chunk `{source['chunk_id']}`"
            )
            st.caption(source["text"])


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        sources_placeholder = st.empty()
        answer_parts: list[str] = []
        sources: list[dict] = []
        error = None
        payload = {
            "session_id": st.session_state.session_id,
            "question": question,
            "top_k": st.session_state.top_k,
            "temperature": st.session_state.temperature,
        }
        try:
            with st.spinner("Searching documents and generating an answer..."):
                with requests.post(
                    f"{API_URL}/chat/stream",
                    json=payload,
                    stream=True,
                    timeout=(15, 180),
                ) as response:
                    if not response.ok:
                        error = api_error(response)
                    else:
                        for line in response.iter_lines(decode_unicode=True):
                            if not line or not line.startswith("data: "):
                                continue
                            event = json.loads(line[6:])
                            if event["type"] == "token":
                                answer_parts.append(event["token"])
                                answer_placeholder.markdown("".join(answer_parts) + "▌")
                            elif event["type"] == "sources":
                                sources = event["sources"]
                            elif event["type"] == "error":
                                error = event["message"]
                                break
            answer = "".join(answer_parts) or (error or NO_ANSWER)
            answer_placeholder.markdown(answer)
            if error:
                st.error(error)
            elif sources:
                with sources_placeholder.expander("Sources"):
                    for source in sources:
                        st.markdown(
                            f"**{source['file_name']}** · {source['page']} · "
                            f"chunk `{source['chunk_id']}`"
                        )
                        st.caption(source["text"])
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            error = f"Chat request failed: {exc}"
            answer_placeholder.error(error)
            st.session_state.messages.append(
                {"role": "assistant", "content": error, "sources": []}
            )
