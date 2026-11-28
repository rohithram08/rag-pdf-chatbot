"""Unit and integration tests for rag_pipeline.py."""

from __future__ import annotations

import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import groq
import httpx
from langchain_core.documents import Document
from reportlab.pdfgen import canvas

from rag_pipeline import (
    build_rag_messages,
    build_vector_store,
    compute_files_signature,
    extract_pdf_documents,
    extract_sources,
    format_groq_error,
    format_history,
    generate_rag_answer,
    list_available_groq_models,
    load_embeddings,
    stream_rag_answer,
)


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid in-memory PDF with one string per page."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for idx, text in enumerate(pages):
        if idx > 0:
            pdf.showPage()
        if text:
            text_obj = pdf.beginText(72, 720)
            for line in text.splitlines():
                text_obj.textLine(line)
            pdf.drawText(text_obj)
    pdf.save()
    return buffer.getvalue()


class FakeStreamingLLM:
    """Minimal fake LLM implementing .stream() and .invoke()."""

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.last_messages = None

    def stream(self, messages):
        self.last_messages = messages
        for text in self.chunks:
            yield SimpleNamespace(content=text)

    def invoke(self, messages):
        self.last_messages = messages
        return SimpleNamespace(content="".join(self.chunks))


class TestRagPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embeddings = load_embeddings()

    def test_compute_files_signature_detects_all_changes(self) -> None:
        base = compute_files_signature([("a.pdf", b"hello")], 1000, 150)
        self.assertEqual(base, compute_files_signature([("a.pdf", b"hello")], 1000, 150))
        self.assertNotEqual(base, compute_files_signature([("b.pdf", b"hello")], 1000, 150))
        self.assertNotEqual(base, compute_files_signature([("a.pdf", b"world")], 1000, 150))
        self.assertNotEqual(base, compute_files_signature([("a.pdf", b"hello")], 500, 150))
        self.assertNotEqual(base, compute_files_signature([("a.pdf", b"hello")], 1000, 100))

    def test_extract_pdf_documents_preserves_metadata_and_handles_mixed_errors(self) -> None:
        valid_pdf = make_pdf_bytes(["Page one discusses Project Orion.", "", "Page three has {braces: true}."])
        blank_pdf = make_pdf_bytes([""])
        corrupt_pdf = b"%PDF-not-a-valid-stream"

        docs, stats, warnings = extract_pdf_documents(
            [
                ("folder/orion_report.pdf", valid_pdf),
                ("scanned.pdf", blank_pdf),
                ("broken.pdf", corrupt_pdf),
                ("zero.pdf", b""),
            ]
        )

        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0].metadata["source"], "orion_report.pdf")
        self.assertEqual(docs[0].metadata["page"], 1)
        self.assertEqual(docs[1].metadata["source"], "orion_report.pdf")
        self.assertEqual(docs[1].metadata["page"], 3)

        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0], {"name": "orion_report.pdf", "pages": 3, "non_empty_pages": 2})
        self.assertEqual(len(warnings), 3)
        self.assertFalse(os.path.exists("temp.pdf"))

    def test_extract_pdf_documents_raises_on_all_unreadable(self) -> None:
        with self.assertRaises(ValueError):
            extract_pdf_documents([("blank.pdf", make_pdf_bytes([""]))])
        with self.assertRaises(ValueError):
            extract_pdf_documents([])

    def test_build_vector_store_validates_chunk_params_and_retrieves(self) -> None:
        with self.assertRaises(ValueError):
            build_vector_store([("a.pdf", make_pdf_bytes(["hello"]))], self.embeddings, chunk_size=0)
        with self.assertRaises(ValueError):
            build_vector_store([("a.pdf", make_pdf_bytes(["hello"]))], self.embeddings, chunk_size=500, chunk_overlap=500)

        pdf_bytes = make_pdf_bytes(
            [
                "The Zephyr spacecraft uses krypton ion thrusters and was launched in 2024.",
                "Quarterly cafeteria menu includes lentil soup on Tuesdays.",
            ]
        )
        corpus = build_vector_store([("zephyr.pdf", pdf_bytes)], self.embeddings, chunk_size=300, chunk_overlap=50)
        self.assertGreaterEqual(corpus.chunk_count, 2)
        retriever = corpus.vector_store.as_retriever(search_kwargs={"k": 1})
        results = retriever.invoke("What propulsion does the Zephyr spacecraft use?")
        self.assertEqual(len(results), 1)
        self.assertIn("krypton", results[0].page_content)
        self.assertEqual(results[0].metadata["source"], "zephyr.pdf")
        self.assertEqual(results[0].metadata["page"], 1)

    def test_build_rag_messages_caps_history_and_escapes_braces(self) -> None:
        docs = [Document(page_content='Config JSON is {"timeout": 30}.', metadata={"source": "cfg.pdf", "page": 2})]
        history = [{"role": "user", "content": f"msg {i}"} for i in range(12)]
        formatted_history = format_history(history, max_messages=4)
        self.assertNotIn("msg 0", formatted_history)
        self.assertIn("msg 8", formatted_history)
        self.assertIn("msg 11", formatted_history)

        messages = build_rag_messages("What is {timeout}?", docs, history, max_history_messages=4)
        self.assertEqual(len(messages), 2)
        self.assertIn('{"timeout": 30}', messages[1].content)
        self.assertIn("What is {timeout}?", messages[1].content)

    def test_stream_and_generate_rag_answer_and_sources(self) -> None:
        pdf_bytes = make_pdf_bytes(["The secret activation code for Atlas is BLUE-FALCON-42."])
        corpus = build_vector_store([("atlas.pdf", pdf_bytes)], self.embeddings)
        retriever = corpus.vector_store.as_retriever(search_kwargs={"k": 2})

        fake_llm = FakeStreamingLLM(["The ", "code ", "is BLUE-FALCON-42."])
        stream, sources = stream_rag_answer("What is the Atlas code?", retriever, fake_llm, [])
        answer = "".join(stream)
        self.assertEqual(answer, "The code is BLUE-FALCON-42.")
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["source"], "atlas.pdf")
        self.assertEqual(sources[0]["page"], 1)

        answer_sync, _ = generate_rag_answer("What is the Atlas code?", retriever, fake_llm, [])
        self.assertEqual(answer_sync, "The code is BLUE-FALCON-42.")

        deduped = extract_sources(
            [
                Document(page_content="Same text", metadata={"source": "a.pdf", "page": 1}),
                Document(page_content="Same text", metadata={"source": "a.pdf", "page": 1}),
            ]
        )
        self.assertEqual(len(deduped), 1)

    def test_list_available_groq_models_filters_and_orders(self) -> None:
        fake_response = SimpleNamespace(
            data=[
                SimpleNamespace(id="whisper-large-v3", active=True),
                SimpleNamespace(id="canopylabs/orpheus-v1-english", active=True),
                SimpleNamespace(id="meta-llama/llama-prompt-guard-2-22m", active=True),
                SimpleNamespace(id="inactive-model", active=False),
                SimpleNamespace(id="qwen/qwen3.8-27b", active=True),
                SimpleNamespace(id="openai/gpt-oss-120b", active=True),
                SimpleNamespace(id="custom-chat-model", active=True),
            ]
        )
        with patch("rag_pipeline.groq.Groq") as mock_groq:
            mock_groq.return_value.models.list.return_value = fake_response
            models, err = list_available_groq_models("gsk_test")
        self.assertIsNone(err)
        self.assertEqual(models, ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "custom-chat-model"])

    def test_format_groq_error_messages(self) -> None:
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp_401 = httpx.Response(401, request=req)
        auth_err = groq.AuthenticationError("bad key", response=resp_401, body=None)
        self.assertIn("Invalid Groq API key", format_groq_error(auth_err))


if __name__ == "__main__":
    unittest.main()
