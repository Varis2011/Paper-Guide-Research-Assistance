from collections.abc import Iterator
from pathlib import Path
from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def load_uploaded_document(content: bytes, filename: str) -> list[Document]:
    """Extract uploaded text or PDF bytes without writing files to disk."""
    source = Path(filename).name
    suffix = Path(source).suffix.lower()
    if suffix == ".txt":
        text = content.decode("utf-8-sig")
        if not text.strip():
            raise ValueError("The document is empty. Choose a file containing text.")
        return [Document(page_content=text, metadata={"source": source})]
    if suffix != ".pdf":
        raise ValueError("Choose a .txt or .pdf file.")

    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported. Upload an unencrypted copy.")
        total_pages = len(reader.pages)
        if total_pages > 200:
            raise ValueError("Choose a PDF with no more than 200 pages.")
        documents = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(Document(
                    page_content=text,
                    metadata={"source": source, "page": number, "total_pages": total_pages},
                ))
    except PdfReadError as error:
        raise ValueError("The PDF could not be read. Upload a valid PDF file.") from error

    if not documents:
        raise ValueError("No readable text was found in this PDF. Scanned or image-only PDFs need OCR first.")
    return documents


def load_text_file(path: str | Path) -> Iterator[Document]:
    source_path = Path(path).expanduser().resolve()

    if source_path.suffix.lower() != ".txt":
        raise ValueError("Only .txt files are supported.")

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Text file does not exist: {source_path}"
        )

    text = source_path.read_text(encoding="utf-8-sig")

    if not text.strip():
        raise ValueError(f"Text file is empty: {source_path}")

    yield Document(
        page_content=text,
        metadata={"source": str(source_path)},
    )
