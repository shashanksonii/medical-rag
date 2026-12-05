"""Storage-level records for patients and documents.

Observations are stored as ``app.extraction.schemas.Observation`` unchanged, so every
stored value keeps its provenance (page, line, evidence snippet), flags and status.
"""

from __future__ import annotations

import re
from datetime import date, datetime

from pydantic import BaseModel, Field, field_validator

from app.extraction.schemas import DateSource, ExtractionResult, ValidationStatus
from app.ingestion.schemas import IngestedDocument

PATIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class PatientRecord(BaseModel):
    patient_id: str
    display_name: str | None = Field(
        default=None, max_length=200, description="Optional pseudonymous label"
    )
    created_at: datetime

    @field_validator("patient_id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not PATIENT_ID_PATTERN.fullmatch(value):
            raise ValueError("patient_id must be 1-64 letters, digits, '_' or '-'")
        return value


class DocumentRecord(BaseModel):
    document_id: str
    patient_id: str
    filename: str
    file_type: str
    source_type: str
    sha256: str
    size_bytes: int
    page_count: int
    observation_date: date | None = None
    date_source: DateSource = DateSource.NOT_FOUND
    report_patient_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    status_counts: dict[str, int] = Field(default_factory=dict)
    uploaded_at: datetime

    @classmethod
    def from_pipeline(
        cls, doc: IngestedDocument, result: ExtractionResult, uploaded_at: datetime
    ) -> DocumentRecord:
        if doc.patient_id is None:
            raise ValueError("A stored document must belong to a patient.")
        return cls(
            document_id=doc.document_id,
            patient_id=doc.patient_id,
            filename=doc.filename,
            file_type=doc.file_type.value,
            source_type=doc.source_type.value,
            sha256=doc.sha256,
            size_bytes=doc.size_bytes,
            page_count=doc.page_count,
            observation_date=result.observation_date,
            date_source=result.date_source,
            report_patient_ids=list(result.report_patient_ids),
            warnings=list(doc.warnings) + list(result.warnings),
            status_counts=result.count_by_status(),
            uploaded_at=uploaded_at,
        )


ALL_STATUSES = frozenset(s.value for s in ValidationStatus)
