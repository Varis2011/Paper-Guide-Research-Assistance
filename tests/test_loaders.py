import pytest

from research_assistant.loaders import load_text_file, load_uploaded_document


def test_text_loader_preserves_content_and_source(tmp_path):
    path = tmp_path / "notes.TXT"
    path.write_text("Research evidence: penelitian.", encoding="utf-8-sig")
    documents = list(load_text_file(path))
    assert len(documents) == 1
    assert documents[0].page_content == "Research evidence: penelitian."
    assert documents[0].metadata["source"] == str(path.resolve())


def test_text_loader_rejects_unusable_inputs(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text(" \n\t", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        list(load_text_file(empty))
    with pytest.raises(FileNotFoundError):
        list(load_text_file(tmp_path / "missing.txt"))
    with pytest.raises(ValueError, match="Only .txt"):
        list(load_text_file(tmp_path / "paper.pdf"))


def test_pdf_upload_extracts_text_and_original_page_numbers(make_pdf):
    content = make_pdf(["Solar uses sunlight.", "", "Wind uses moving air."])
    documents = load_uploaded_document(content, "paper.PDF")
    assert [doc.page_content.strip() for doc in documents] == ["Solar uses sunlight.", "Wind uses moving air."]
    assert [doc.metadata["page"] for doc in documents] == [1, 3]
    assert all(doc.metadata["source"] == "paper.PDF" for doc in documents)
    assert all(doc.metadata["total_pages"] == 3 for doc in documents)


def test_pdf_upload_rejects_no_text_encryption_and_invalid_files(make_pdf):
    with pytest.raises(ValueError, match="OCR"):
        load_uploaded_document(make_pdf([""]), "scan.pdf")
    with pytest.raises(ValueError, match="Password-protected"):
        load_uploaded_document(make_pdf(["Secret"], password="test"), "locked.pdf")
    with pytest.raises(ValueError, match="could not be read"):
        load_uploaded_document(b"not a pdf", "broken.pdf")
    with pytest.raises(ValueError, match="200 pages"):
        load_uploaded_document(make_pdf([""] * 201), "long.pdf")


def test_uploaded_text_still_supports_utf8():
    documents = load_uploaded_document("Research: penelitian".encode("utf-8-sig"), "notes.txt")
    assert documents[0].page_content == "Research: penelitian"
