"""Streamlit AppTest integration tests for app.py."""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest


class FakeUploadedFile:
    """Mimics Streamlit's UploadedFile interface for AppTest."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def make_test_pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, text)
    pdf.save()
    return buffer.getvalue()


class TestStreamlitApp(unittest.TestCase):
    def test_app_boots_cleanly_without_secrets_or_env_key(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            at = AppTest.from_file("app.py", default_timeout=60)
            at.run()

        self.assertFalse(at.exception, f"Unexpected exception: {at.exception}")
        self.assertTrue(any("Enter your Groq API key" in elem.value for elem in at.info))
        self.assertTrue(at.chat_input[0].disabled)

    def test_app_boots_cleanly_with_env_key_and_no_pdf(self) -> None:
        if not os.getenv("GROQ_API_KEY"):
            self.skipTest("GROQ_API_KEY not set in environment")

        at = AppTest.from_file("app.py", default_timeout=60)
        at.run()

        self.assertFalse(at.exception, f"Unexpected exception: {at.exception}")
        self.assertTrue(any("Groq API key loaded" in elem.value for elem in at.success))
        self.assertTrue(any("Upload one or more PDF files" in elem.value for elem in at.info))
        self.assertTrue(at.chat_input[0].disabled)

    def test_end_to_end_pdf_upload_live_chat_switch_and_clear(self) -> None:
        if not os.getenv("GROQ_API_KEY"):
            self.skipTest("GROQ_API_KEY not set in environment")

        pdf_one = [FakeUploadedFile("lunar_notes.pdf", make_test_pdf("The internal codename for the lunar greenhouse is PROJECT EMERALD-9."))]
        pdf_two = [FakeUploadedFile("mars_notes.pdf", make_test_pdf("The rover battery capacity is 4800 watt-hours."))]
        current_files = list(pdf_one)

        with patch("streamlit.file_uploader", side_effect=lambda *args, **kwargs: list(current_files)):
            at = AppTest.from_file("app.py", default_timeout=60)
            at.run()
            self.assertFalse(at.exception, f"Indexing exception: {at.exception}")
            self.assertFalse(at.chat_input[0].disabled)
            self.assertTrue(any("lunar_notes.pdf" in elem.value for elem in at.success))

            at.chat_input[0].set_value("What is the internal codename for the lunar greenhouse?").run()
            self.assertFalse(at.exception, f"Chat exception: {at.exception}")

            messages = at.session_state["messages"]
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[0]["role"], "user")
            self.assertEqual(messages[1]["role"], "assistant")
            normalized = messages[1]["content"].upper().replace("\u2011", "-").replace("\u2013", "-")
            self.assertIn("EMERALD-9", normalized)
            self.assertTrue(messages[1]["sources"])
            self.assertEqual(messages[1]["sources"][0]["source"], "lunar_notes.pdf")

            # Verify Clear Chat History button works cleanly
            clear_buttons = [b for b in at.sidebar.button if b.label == "Clear Chat History"]
            self.assertEqual(len(clear_buttons), 1)
            clear_buttons[0].click().run()
            self.assertFalse(at.exception, f"Clear chat exception: {at.exception}")
            self.assertEqual(len(at.session_state["messages"]), 0)

            # Switch PDF and confirm automatic re-indexing
            current_files[:] = pdf_two
            at.run()
            self.assertFalse(at.exception, f"Switch PDF exception: {at.exception}")
            self.assertTrue(any("mars_notes.pdf" in elem.value for elem in at.success))

            # Remove all PDFs and confirm state resets cleanly
            current_files[:] = []
            at.run()
            self.assertFalse(at.exception, f"Clear PDF exception: {at.exception}")
            self.assertTrue(at.chat_input[0].disabled)
            self.assertIsNone(at.session_state["corpus"])


if __name__ == "__main__":
    unittest.main()
