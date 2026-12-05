"""Build an ``IngestedDocument`` straight from text lines (no PDF/OCR needed).

Used to create synthetic longitudinal histories quickly and reproducibly. The text
then goes through the real extraction and validation code, exactly like a PDF would.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from app.ingestion.schemas import (
    ExtractionMethod,
    FileType,
    IngestedDocument,
    PageText,
    SourceType,
    TextLine,
)


def text_document(
    lines: list[str],
    *,
    document_id: str,
    patient_id: str | None,
    filename: str = "synthetic_report.pdf",
    method: ExtractionMethod = ExtractionMethod.PDF_TEXT,
    ocr_confidence: float | None = None,
) -> IngestedDocument:
    text = "\n".join(lines)
    page = PageText(
        page_number=1,
        method=method,
        raw_text=text,
        clean_text=text,
        lines=[
            TextLine(line_number=i, text=t, bbox=(50.0, 20.0 * i, 500.0, 20.0 * i + 12))
            for i, t in enumerate(lines, start=1)
        ],
        coordinate_unit="pt" if method is ExtractionMethod.PDF_TEXT else "px",
        width=595,
        height=842,
        ocr_confidence=ocr_confidence,
    )
    data = f"{document_id}\n{text}".encode()
    return IngestedDocument(
        document_id=document_id,
        patient_id=patient_id,
        filename=filename,
        file_type=FileType.PDF,
        source_type=(
            SourceType.DIGITAL_PDF
            if method is ExtractionMethod.PDF_TEXT
            else SourceType.SCANNED_PDF
        ),
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        page_count=1,
        pages=[page],
        ingested_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
