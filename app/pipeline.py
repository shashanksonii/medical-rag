"""Report processing pipeline: file -> text -> observations -> storage.

``process_report`` is what the upload endpoint and the CLI scripts call:

1. ingest the file (Milestone 2: PyMuPDF text layer, Tesseract OCR when needed)
2. extract and validate observations (Milestone 3)
3. store the document and every observation with its status and flags (Milestone 4)

Nothing is dropped: needs-review and invalid observations are stored too, with their
flags, so a person can check them. Later stages use only ``valid`` observations.
"""

from __future__ import annotations

import logging
from datetime import date

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.database.errors import NotFoundError
from app.database.records import DocumentRecord
from app.database.repository import Repository, utcnow
from app.extraction.schemas import ExtractionResult
from app.extraction.service import extract_observations
from app.ingestion.ocr import OCRBackend
from app.ingestion.schemas import IngestedDocument
from app.ingestion.service import ingest_bytes

logger = logging.getLogger(__name__)


class ProcessedReport(BaseModel):
    document: DocumentRecord
    observation_count: int
    unparsed_line_count: int
    warnings: list[str]


def store_extraction(
    repo: Repository, doc: IngestedDocument, result: ExtractionResult
) -> ProcessedReport:
    record = DocumentRecord.from_pipeline(doc, result, uploaded_at=utcnow())
    stored = repo.add_document(record, result.observations)
    logger.info(
        "Stored document_id=%s observations=%d statuses=%s",
        stored.document_id,
        len(result.observations),
        stored.status_counts,
    )
    return ProcessedReport(
        document=stored,
        observation_count=len(result.observations),
        unparsed_line_count=len(result.unparsed_lines),
        warnings=stored.warnings,
    )


def process_report(
    data: bytes,
    filename: str,
    patient_id: str,
    repo: Repository,
    *,
    settings: Settings | None = None,
    ocr: OCRBackend | None = None,
    date_order: str = "DMY",
    today: date | None = None,
) -> ProcessedReport:
    """Ingest, extract and store one report for an existing patient."""
    settings = settings or get_settings()
    if repo.get_patient(patient_id) is None:
        raise NotFoundError(f"Patient {patient_id} does not exist.")
    doc = ingest_bytes(data, filename, patient_id=patient_id, settings=settings, ocr=ocr)
    result = extract_observations(doc, date_order=date_order, today=today)
    return store_extraction(repo, doc, result)
