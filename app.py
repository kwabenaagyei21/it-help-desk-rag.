import os
import sqlite3

import streamlit as st

from rag import RagError, answer_question, build_index, load_sample, read_upload


def api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except FileNotFoundError:
        return ""


def show_answer(answer, sources):
    st.markdown(answer)
    if sources:
        with st.expander("Source passages"):
            for source in sources:
                st.text(f"{source.source} · passage {source.chunk_id} · similarity {source.similarity:.2f}")
                st.text(source.text)


st.set_page_config(page_title="IT Help Desk Knowledge Base", page_icon="📚")
st.title("IT Help Desk Knowledge Base")
st.caption("Ask a question about your IT guides and check the source passages.")
key = api_key()
if not key:
    st.info("Add GEMINI_API_KEY to your environment or Streamlit Secrets to enable indexing and chat.")

with st.sidebar:
    st.header("Documents")
    mode = st.radio("Source", ("Sample IT guides", "Upload documents"))
    uploads = []
    if mode == "Upload documents":
        st.caption("Text is sent to Gemini. Use public or sample documents and omit sensitive data.")
        uploads = st.file_uploader(
            "Up to 3 files, 1 MB each", type=["pdf", "txt", "md"], accept_multiple_files=True
        )
    if st.button("Build index", disabled=not key):
        try:
            if mode == "Upload documents" and not 1 <= len(uploads) <= 3:
                raise RagError("Choose one to three documents.")
            sections = load_sample() if mode == "Sample IT guides" else [
                section
                for file in uploads
                for section in read_upload(file.name, file.getvalue())
            ]
            with st.spinner("Embedding document passages…"):
                index, count = build_index(key, sections)
        except (RagError, sqlite3.Error) as error:
            st.error(str(error))
        else:
            st.session_state.index = index
            st.session_state.description = f"{mode} · {count} indexed passages"
            st.session_state.history = []
    if "index" in st.session_state:
        st.success(st.session_state.description)
        if st.button("Clear index and chat"):
            for field in ("index", "description", "history"):
                st.session_state.pop(field, None)

history = st.session_state.get("history", [])
if "index" not in st.session_state:
    st.markdown("Choose **Sample IT guides** and click **Build index** to get started.")
elif not history:
    st.markdown("**Try asking** What should I check first when several people lose office Wi-Fi?")

for question, answer, sources in history:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        show_answer(answer, sources)

question = st.chat_input(
    "Ask a standalone question about the indexed documents",
    max_chars=1000,
    disabled=not key or "index" not in st.session_state,
)
if question and question.strip():
    question = question.strip()
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the knowledge base…"):
                answer, sources = answer_question(key, st.session_state.index, question)
        except (RagError, sqlite3.Error) as error:
            st.error(str(error))
        else:
            show_answer(answer, sources)
            st.session_state.history = [*history, (question, answer, sources)][-8:]
