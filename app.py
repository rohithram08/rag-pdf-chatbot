"""Streamlit UI for the RAG PDF Chatbot."""

from __future__ import annotations

import hashlib
import os

from dotenv import load_dotenv
import streamlit as st

from rag_pipeline import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    build_vector_store,
    compute_files_signature,
    create_llm,
    format_groq_error,
    list_available_groq_models,
    load_embeddings,
    stream_rag_answer,
)

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide",
)

load_dotenv()


def resolve_configured_api_key() -> tuple[str, str]:
    """Safely look up GROQ_API_KEY from environment variables or st.secrets."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key, "environment"

    try:
        if "GROQ_API_KEY" in st.secrets:
            secret_key = str(st.secrets["GROQ_API_KEY"]).strip()
            if secret_key:
                return secret_key, "secrets"
    except Exception:
        # Missing or unreadable .streamlit/secrets.toml should not crash the app.
        pass

    return "", ""


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    """Cache the HuggingFace sentence-transformer embedding model across reruns."""
    return load_embeddings()


@st.cache_data(ttl=300, show_spinner=False)
def get_groq_models(api_key_hash: str, _api_key: str) -> tuple[list[str], str | None]:
    """Fetch active Groq chat models, keyed by API key hash rather than raw secret."""
    del api_key_hash
    return list_available_groq_models(_api_key)


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "messages": [],
        "docs_signature": None,
        "docs_content_signature": None,
        "corpus": None,
        "index_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_index_state() -> None:
    """Reset the indexed vector store and document tracking metadata."""
    st.session_state.docs_signature = None
    st.session_state.docs_content_signature = None
    st.session_state.corpus = None
    st.session_state.index_error = None


def render_sources(sources: list[dict]) -> None:
    """Render retrieved PDF source citations inside a compact expander."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for src in sources:
            st.markdown(f"**{src['source']}** — Page {src['page']}")
            st.caption(src["snippet"])


init_session_state()

configured_key, key_source = resolve_configured_api_key()

with st.sidebar:
    st.header("Configuration")

    if configured_key:
        st.success(f"Groq API key loaded from {key_source}.")
        manual_key = st.text_input(
            "Override Groq API Key (optional)",
            type="password",
            placeholder="gsk_...",
        ).strip()
        api_key = manual_key or configured_key
    else:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Set GROQ_API_KEY in .env, environment variables, or .streamlit/secrets.toml, or paste it here.",
        ).strip()

    if api_key:
        key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        available_models, model_lookup_error = get_groq_models(key_hash, api_key)
        if model_lookup_error:
            st.warning(model_lookup_error)
    else:
        available_models = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

    selected_model = st.selectbox(
        "Groq Model",
        options=available_models,
        index=0,
    )

    st.divider()
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF document(s)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    with st.expander("Advanced Settings", expanded=False):
        top_k = st.slider("Retrieved chunks (Top-K)", min_value=1, max_value=10, value=DEFAULT_TOP_K)
        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=300,
            max_value=2000,
            value=DEFAULT_CHUNK_SIZE,
            step=100,
        )
        max_overlap = max(0, min(400, chunk_size - 50))
        default_overlap = min(DEFAULT_CHUNK_OVERLAP, max_overlap)
        chunk_overlap = st.slider(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=max_overlap,
            value=default_overlap,
            step=50,
        )
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)

    clear_chat_slot = st.empty()

st.title("📄 PDF RAG Chatbot")
st.caption("Upload one or more PDFs and ask questions grounded in their contents using FAISS & Groq.")

if not uploaded_files:
    if st.session_state.docs_signature is not None:
        clear_index_state()
        st.session_state.messages = []
else:
    file_payloads = [(uf.name, uf.getvalue()) for uf in uploaded_files]
    content_signature = compute_files_signature(file_payloads, 0, 0)
    new_signature = compute_files_signature(file_payloads, chunk_size, chunk_overlap)

    if new_signature != st.session_state.docs_signature:
        if (
            st.session_state.docs_content_signature is not None
            and content_signature != st.session_state.docs_content_signature
        ):
            st.session_state.messages = []

        st.session_state.index_error = None
        with st.spinner("Extracting text and building FAISS index..."):
            try:
                embeddings = get_embeddings()
                corpus = build_vector_store(
                    files=file_payloads,
                    embeddings=embeddings,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                st.session_state.corpus = corpus
                st.session_state.docs_signature = new_signature
                st.session_state.docs_content_signature = content_signature
            except Exception as exc:
                st.session_state.corpus = None
                st.session_state.docs_signature = new_signature
                st.session_state.docs_content_signature = content_signature
                st.session_state.index_error = str(exc)

if st.session_state.index_error:
    st.error(f"Could not index uploaded PDF(s): {st.session_state.index_error}")
elif st.session_state.corpus is not None:
    corpus = st.session_state.corpus
    for warning in corpus.warnings:
        st.warning(warning)

    file_summary = ", ".join(
        f"{stat['name']} ({stat['non_empty_pages']}/{stat['pages']} pages)"
        for stat in corpus.file_stats
    )
    st.success(f"Indexed {len(corpus.file_stats)} PDF(s): {file_summary} — {corpus.chunk_count} chunks ready.")

if not api_key:
    st.info("Enter your Groq API key in the sidebar (or set `GROQ_API_KEY`) to start chatting.")
elif not uploaded_files:
    st.info("Upload one or more PDF files in the sidebar to begin.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

ready_to_chat = bool(api_key and st.session_state.corpus is not None and not st.session_state.index_error)

user_input = st.chat_input(
    "Ask something about the uploaded PDF(s)..." if ready_to_chat else "Configure your API key and upload a PDF first...",
    disabled=not ready_to_chat,
)

if user_input and ready_to_chat:
    prior_history = list(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(user_input)

    retriever = st.session_state.corpus.vector_store.as_retriever(
        search_kwargs={"k": top_k}
    )
    llm = create_llm(api_key=api_key, model=selected_model, temperature=temperature)

    with st.chat_message("assistant"):
        try:
            token_stream, sources = stream_rag_answer(
                query=user_input,
                retriever=retriever,
                llm=llm,
                chat_history=prior_history,
            )
            answer_text = st.write_stream(token_stream)
            if not isinstance(answer_text, str):
                answer_text = "".join(answer_text) if answer_text else ""
            if not answer_text.strip():
                answer_text = "I could not generate a response from the document context."
                st.markdown(answer_text)
            render_sources(sources)

            st.session_state.messages.append({"role": "user", "content": user_input})
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                }
            )
        except Exception as exc:
            st.error(format_groq_error(exc))

if st.session_state.messages:
    if clear_chat_slot.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
