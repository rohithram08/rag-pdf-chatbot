"""Core RAG pipeline utilities for PDF ingestion, FAISS indexing, and Groq Q&A."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover - fallback if langchain-huggingface is absent
    from langchain_community.embeddings import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4

PREFERRED_GROQ_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)

FALLBACK_GROQ_MODELS: list[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

NON_CHAT_MODEL_KEYWORDS: tuple[str, ...] = (
    "whisper",
    "orpheus",
    "prompt-guard",
    "safeguard",
    "tts",
    "stt",
    "guard",
)

SYSTEM_PROMPT = """You are a helpful, precise PDF assistant.
Answer the user's question using ONLY the provided PDF context below.
- If the context does not contain enough information to answer, clearly state that you could not find the answer in the uploaded PDF(s).
- Do not fabricate facts, numbers, or citations that are not supported by the context.
- When citing information, mention the source file name and page number when available."""

HUMAN_PROMPT = """Context from uploaded PDF(s):
{context}

Recent conversation history:
{history}

Question:
{input}"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)


@dataclass(frozen=True)
class IndexedCorpus:
    """Container holding a built FAISS vector store and corpus statistics."""

    vector_store: FAISS
    file_stats: list[dict[str, Any]]
    chunk_count: int
    warnings: list[str]


def compute_files_signature(
    files: Sequence[tuple[str, bytes]],
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Return a deterministic SHA-256 signature for uploaded PDFs and chunk settings."""
    hasher = hashlib.sha256()
    hasher.update(f"chunk={chunk_size}:overlap={chunk_overlap};".encode("utf-8"))
    for name, content in files:
        hasher.update(name.encode("utf-8", errors="replace"))
        hasher.update(f":{len(content)}:".encode("utf-8"))
        hasher.update(hashlib.sha256(content).digest())
    return hasher.hexdigest()


def load_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Load HuggingFace embeddings, falling back to local cache if offline."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        return HuggingFaceEmbeddings(model_name=model_name)
    except Exception:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"local_files_only": True},
        )


def extract_pdf_documents(
    files: Sequence[tuple[str, bytes]],
) -> tuple[list[Document], list[dict[str, Any]], list[str]]:
    """Extract non-empty page Documents from in-memory PDF byte payloads."""
    if not files:
        raise ValueError("No PDF files provided.")

    all_docs: list[Document] = []
    file_stats: list[dict[str, Any]] = []
    warnings: list[str] = []

    with tempfile.TemporaryDirectory(prefix="rag_pdf_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, (raw_name, raw_bytes) in enumerate(files):
            safe_name = Path(raw_name).name or f"document_{idx + 1}.pdf"
            if not raw_bytes:
                warnings.append(f"'{safe_name}' is empty (0 bytes) and was skipped.")
                continue

            temp_pdf_path = tmp_root / f"upload_{idx}.pdf"
            temp_pdf_path.write_bytes(raw_bytes)

            try:
                loader = PyPDFLoader(str(temp_pdf_path))
                pages = loader.load()
            except Exception as exc:
                warnings.append(f"Could not read '{safe_name}': {exc}")
                continue

            non_empty_pages = 0
            for page_idx, doc in enumerate(pages):
                text = (doc.page_content or "").strip()
                if not text:
                    continue
                non_empty_pages += 1
                raw_page = doc.metadata.get("page", page_idx)
                page_number = raw_page + 1 if isinstance(raw_page, int) else page_idx + 1
                doc.metadata = {
                    **doc.metadata,
                    "source": safe_name,
                    "page": page_number,
                }
                all_docs.append(doc)

            if non_empty_pages == 0:
                warnings.append(
                    f"'{safe_name}' contains no extractable text (it may be scanned or image-only)."
                )
            else:
                file_stats.append(
                    {
                        "name": safe_name,
                        "pages": len(pages),
                        "non_empty_pages": non_empty_pages,
                    }
                )

    if not all_docs:
        detail = " ".join(warnings) if warnings else "No extractable text was found in the uploaded PDF(s)."
        raise ValueError(detail)

    return all_docs, file_stats, warnings


def build_vector_store(
    files: Sequence[tuple[str, bytes]],
    embeddings: HuggingFaceEmbeddings,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IndexedCorpus:
    """Parse uploaded PDFs, split into chunks, and build a FAISS index."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    documents, file_stats, warnings = extract_pdf_documents(files)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = [
        chunk
        for chunk in splitter.split_documents(documents)
        if chunk.page_content and chunk.page_content.strip()
    ]
    if not chunks:
        raise ValueError("Document splitting produced no non-empty text chunks.")

    vector_store = FAISS.from_documents(chunks, embeddings)
    return IndexedCorpus(
        vector_store=vector_store,
        file_stats=file_stats,
        chunk_count=len(chunks),
        warnings=warnings,
    )


def list_available_groq_models(api_key: str) -> tuple[list[str], str | None]:
    """Query active chat-capable models from Groq API, ordering preferred ones first."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return list(FALLBACK_GROQ_MODELS), "No Groq API key provided."

    try:
        client = groq.Groq(api_key=clean_key)
        response = client.models.list()
    except Exception as exc:
        return list(FALLBACK_GROQ_MODELS), format_groq_error(exc)

    chat_models: list[str] = []
    for model_info in getattr(response, "data", []):
        model_id = getattr(model_info, "id", "")
        if not model_id:
            continue
        if getattr(model_info, "active", True) is False:
            continue
        lowered = model_id.lower()
        if any(keyword in lowered for keyword in NON_CHAT_MODEL_KEYWORDS):
            continue
        chat_models.append(model_id)

    if not chat_models:
        return list(FALLBACK_GROQ_MODELS), None

    preferred_rank = {name: idx for idx, name in enumerate(PREFERRED_GROQ_MODELS)}
    chat_models.sort(key=lambda m: (preferred_rank.get(m, len(PREFERRED_GROQ_MODELS)), m))
    return chat_models, None


def format_context(docs: Sequence[Document]) -> str:
    """Format retrieved LangChain Documents with file and page metadata."""
    sections: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Uploaded PDF")
        page = doc.metadata.get("page", "?")
        content = doc.page_content.strip()
        sections.append(f"[{idx}] (Source: {source}, Page {page})\n{content}")
    return "\n\n---\n\n".join(sections)


def extract_sources(docs: Sequence[Document], snippet_chars: int = 240) -> list[dict[str, Any]]:
    """Extract deduplicated source metadata and short text snippets for UI display."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, Any, str]] = set()
    for doc in docs:
        source = str(doc.metadata.get("source", "Uploaded PDF"))
        page = doc.metadata.get("page", "?")
        text = " ".join((doc.page_content or "").split())
        snippet = text[:snippet_chars] + ("..." if len(text) > snippet_chars else "")
        key = (source, page, snippet)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": source, "page": page, "snippet": snippet})
    return sources


def format_history(
    chat_history: Sequence[dict[str, Any]],
    max_messages: int = 8,
) -> str:
    """Format recent prior messages into plain dialogue lines without duplicating the active query."""
    if not chat_history:
        return "None"
    recent = chat_history[-max_messages:]
    lines = []
    for msg in recent:
        role = str(msg.get("role", "user")).capitalize()
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def build_rag_messages(
    query: str,
    docs: Sequence[Document],
    chat_history: Sequence[dict[str, Any]],
    max_history_messages: int = 8,
):
    """Build structured chat prompt messages for the LLM."""
    context_text = format_context(docs) if docs else "No relevant excerpts retrieved."
    history_text = format_history(chat_history, max_messages=max_history_messages)
    return RAG_PROMPT.format_messages(
        context=context_text,
        history=history_text,
        input=query,
    )


def create_llm(api_key: str, model: str, temperature: float = 0.0) -> ChatGroq:
    """Instantiate a ChatGroq client."""
    return ChatGroq(
        model=model,
        temperature=temperature,
        groq_api_key=api_key,
    )


def stream_rag_answer(
    query: str,
    retriever: Any,
    llm: Any,
    chat_history: Sequence[dict[str, Any]],
) -> tuple[Iterator[str], list[dict[str, Any]]]:
    """Retrieve matching PDF chunks and return a streaming text generator + source citations."""
    docs = retriever.invoke(query)
    messages = build_rag_messages(query, docs, chat_history)
    sources = extract_sources(docs)

    def _token_stream() -> Iterator[str]:
        for chunk in llm.stream(messages):
            content = getattr(chunk, "content", None)
            if isinstance(content, str) and content:
                yield content

    return _token_stream(), sources


def generate_rag_answer(
    query: str,
    retriever: Any,
    llm: Any,
    chat_history: Sequence[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Non-streaming variant returning the full answer string and source citations."""
    docs = retriever.invoke(query)
    messages = build_rag_messages(query, docs, chat_history)
    sources = extract_sources(docs)
    response = llm.invoke(messages)
    content = getattr(response, "content", str(response))
    return content, sources


def format_groq_error(exc: Exception) -> str:
    """Convert Groq / LangChain / network errors into clear, actionable messages."""
    if isinstance(exc, groq.AuthenticationError):
        return "Invalid Groq API key. Please check your GROQ_API_KEY and try again."
    if isinstance(exc, groq.RateLimitError):
        return "Groq API rate limit reached. Please wait a moment and try again."
    if isinstance(exc, groq.NotFoundError):
        return f"Selected Groq model is unavailable for this API key: {exc}"
    if isinstance(exc, groq.APIConnectionError):
        return "Unable to connect to the Groq API. Please check your internet connection."
    if isinstance(exc, groq.APIStatusError):
        return f"Groq API error ({exc.status_code}): {exc.message}"
    return f"An error occurred while generating the answer: {exc}"
