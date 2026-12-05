import os

import pytest


@pytest.fixture(autouse=True)
def isolate_settings_environment(monkeypatch):
    """Keep developer credentials and configuration out of offline tests."""
    for name in tuple(os.environ):
        if name.startswith("RESEARCH_") or name in {
            "GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY",
        }:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def make_pdf():
    """Build small PDFs with a real text stream, no extra generation library."""
    from io import BytesIO
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

    def create(page_texts, password=None):
        writer = PdfWriter()
        for text in page_texts:
            page = writer.add_blank_page(width=612, height=792)
            if text:
                font = DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                })
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
                })
                stream = DecodedStreamObject()
                escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                stream.set_data(f"BT /F1 12 Tf 50 700 Td ({escaped}) Tj ET".encode("ascii"))
                page[NameObject("/Contents")] = stream
        if password:
            writer.encrypt(password)
        buffer = BytesIO()
        writer.write(buffer)
        return buffer.getvalue()
    return create
