"""Milestone 4: upload pipeline (ingest -> extract -> validate -> store)."""

from __future__ import annotations

import pytest

from app.database import DuplicateDocumentError, InMemoryRepository, NotFoundError
from app.ingestion.errors import UnsupportedFileTypeError
from app.pipeline import process_report
from tests import factories as f

LINES = [
    "SYNTHETIC LABORATORY REPORT",
    "Patient ID: P001",
    "Collection Date: 12/08/2026",
    "Hemoglobin  13.2  g/dL  12.0 - 16.0",
    "Glucose  105 H  mg/dL  70 - 99",
]


def png_report() -> bytes:
    return f.png_bytes(f.render_report_image())


@pytest.fixture
def repo():
    repo = InMemoryRepository()
    repo.add_patient("P001")
    return repo


def test_image_report_is_stored_with_provenance(repo, settings):
    ocr = f.FakeOCR(LINES, confidence=91.0)
    result = process_report(png_report(), "lab.png", "P001", repo, settings=settings, ocr=ocr)
    assert result.observation_count == 2
    assert result.document.source_type == "image"
    assert result.document.status_counts["valid"] == 2
    stored = repo.list_observations("P001")
    assert {o.test_name_normalized for o in stored} == {"hemoglobin", "glucose"}
    assert all(o.extraction_method == "ocr" and o.ocr_confidence == 91.0 for o in stored)
    assert stored[0].observation_date.isoformat() == "2026-08-12"


def test_all_statuses_are_stored(repo, settings):
    ocr = f.FakeOCR(["Patient ID: P999", *LINES[2:]])  # ID mismatch -> needs_review
    process_report(png_report(), "lab.png", "P001", repo, settings=settings, ocr=ocr)
    stored = repo.list_observations("P001")
    assert stored and all(o.validation_status.value == "needs_review" for o in stored)
    assert all("patient_id_mismatch" in o.flags for o in stored)
    assert repo.list_observations("P001", statuses=["valid"]) == []


def test_same_file_twice(repo, settings):
    data = png_report()
    process_report(data, "a.png", "P001", repo, settings=settings, ocr=f.FakeOCR(LINES))
    with pytest.raises(DuplicateDocumentError):
        process_report(data, "b.png", "P001", repo, settings=settings, ocr=f.FakeOCR(LINES))


def test_unknown_patient_and_bad_file(repo, settings):
    with pytest.raises(NotFoundError):
        process_report(
            png_report(), "a.png", "NOBODY", repo, settings=settings, ocr=f.FakeOCR(LINES)
        )
    with pytest.raises(UnsupportedFileTypeError):
        process_report(
            b"hello world", "a.txt", "P001", repo, settings=settings, ocr=f.FakeOCR(LINES)
        )
    assert repo.list_documents("P001") == []
