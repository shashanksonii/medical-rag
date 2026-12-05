"""SQLAlchemy implementation of the repository (PostgreSQL in normal use)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.database.errors import AlreadyExistsError, DuplicateDocumentError, NotFoundError
from app.database.models import Base, DocumentRow, ObservationRow, PatientRow
from app.database.records import DocumentRecord, PatientRecord
from app.database.repository import (
    _check_statuses,
    check_document,
    observation_sort_key,
    utcnow,
)
from app.extraction.schemas import DateSource, Observation, ValidationStatus

_OBS_FIELDS = (
    "observation_id",
    "document_id",
    "patient_id",
    "test_name_original",
    "test_name_normalized",
    "value",
    "value_operator",
    "value_text",
    "value_raw",
    "abnormal_flag_as_printed",
    "unit",
    "normalized_unit",
    "reference_low",
    "reference_high",
    "reference_text",
    "observation_date",
    "source_page",
    "source_line_number",
    "evidence_snippet",
    "extraction_method",
    "ocr_confidence",
)


def make_engine(url: str, *, echo: bool = False) -> Engine:
    kwargs: dict = {"echo": echo, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        # SQLite ignores foreign keys (and ON DELETE CASCADE) unless switched on.
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _record):  # pragma: no cover - trivial
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def _patient(row: PatientRow) -> PatientRecord:
    return PatientRecord(
        patient_id=row.patient_id, display_name=row.display_name, created_at=row.created_at
    )


def _document(row: DocumentRow) -> DocumentRecord:
    return DocumentRecord(
        document_id=row.document_id,
        patient_id=row.patient_id,
        filename=row.filename,
        file_type=row.file_type,
        source_type=row.source_type,
        sha256=row.sha256,
        size_bytes=row.size_bytes,
        page_count=row.page_count,
        observation_date=row.observation_date,
        date_source=DateSource(row.date_source),
        report_patient_ids=list(row.report_patient_ids or []),
        warnings=list(row.warnings or []),
        status_counts=dict(row.status_counts or {}),
        uploaded_at=row.uploaded_at,
    )


def _observation(row: ObservationRow) -> Observation:
    data = {name: getattr(row, name) for name in _OBS_FIELDS}
    data["date_source"] = DateSource(row.date_source)
    data["flags"] = list(row.flags or [])
    data["validation_status"] = ValidationStatus(row.validation_status)
    return Observation(**data)


def _observation_row(obs: Observation) -> ObservationRow:
    data = {name: getattr(obs, name) for name in _OBS_FIELDS}
    return ObservationRow(
        **data,
        date_source=obs.date_source.value,
        flags=list(obs.flags),
        validation_status=obs.validation_status.value,
    )


class SqlAlchemyRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    @classmethod
    def from_url(cls, url: str, *, echo: bool = False) -> SqlAlchemyRepository:
        return cls(make_engine(url, echo=echo))

    def create_all(self) -> None:
        """Create tables directly (tests/demos). Real databases use ``alembic upgrade head``."""
        Base.metadata.create_all(self.engine)

    # --- patients -----------------------------------------------------------------
    def add_patient(self, patient_id: str, display_name: str | None = None) -> PatientRecord:
        record = PatientRecord(
            patient_id=patient_id, display_name=display_name, created_at=utcnow()
        )
        try:
            with self._sessions.begin() as s:
                s.add(PatientRow(**record.model_dump()))
        except IntegrityError as exc:
            raise AlreadyExistsError(f"Patient {patient_id} already exists.") from exc
        return record

    def get_patient(self, patient_id: str) -> PatientRecord | None:
        with Session(self.engine) as s:
            row = s.get(PatientRow, patient_id)
            return _patient(row) if row else None

    def list_patients(self) -> list[PatientRecord]:
        with Session(self.engine) as s:
            rows = s.scalars(select(PatientRow).order_by(PatientRow.patient_id))
            return [_patient(r) for r in rows]

    # --- documents ----------------------------------------------------------------
    def add_document(
        self, document: DocumentRecord, observations: list[Observation]
    ) -> DocumentRecord:
        check_document(document, observations)
        with self._sessions.begin() as s:
            if s.get(PatientRow, document.patient_id) is None:
                raise NotFoundError(f"Patient {document.patient_id} does not exist.")
            if s.get(DocumentRow, document.document_id) is not None:
                raise AlreadyExistsError(f"Document {document.document_id} already exists.")
            existing = s.scalar(
                select(DocumentRow.document_id).where(
                    DocumentRow.patient_id == document.patient_id,
                    DocumentRow.sha256 == document.sha256,
                )
            )
            if existing is not None:
                raise DuplicateDocumentError(
                    "This file was already uploaded for this patient.", existing
                )
            data = document.model_dump()
            data["date_source"] = document.date_source.value
            s.add(DocumentRow(**data))
            s.flush()  # parent row first, so observation foreign keys are satisfied
            s.add_all(_observation_row(o) for o in observations)
        return document

    def get_document(self, patient_id: str, document_id: str) -> DocumentRecord | None:
        with Session(self.engine) as s:
            row = s.get(DocumentRow, document_id)
            if row is None or row.patient_id != patient_id:
                return None
            return _document(row)

    def list_documents(self, patient_id: str) -> list[DocumentRecord]:
        with Session(self.engine) as s:
            rows = s.scalars(
                select(DocumentRow)
                .where(DocumentRow.patient_id == patient_id)
                .order_by(DocumentRow.uploaded_at, DocumentRow.document_id)
            )
            return [_document(r) for r in rows]

    def delete_document(self, patient_id: str, document_id: str) -> None:
        with self._sessions.begin() as s:
            row = s.get(DocumentRow, document_id)
            if row is None or row.patient_id != patient_id:
                raise NotFoundError(f"Document {document_id} not found for this patient.")
            s.delete(row)  # observations go with it (ORM cascade + ON DELETE CASCADE)

    # --- observations -------------------------------------------------------------
    def list_observations(
        self,
        patient_id: str,
        *,
        test_names: Iterable[str] | None = None,
        statuses: Iterable[str] | None = None,
        start: date | None = None,
        end: date | None = None,
        document_id: str | None = None,
    ) -> list[Observation]:
        wanted_status = _check_statuses(statuses)
        query = select(ObservationRow).where(ObservationRow.patient_id == patient_id)
        if test_names is not None:
            query = query.where(ObservationRow.test_name_normalized.in_(list(test_names)))
        if wanted_status is not None:
            query = query.where(ObservationRow.validation_status.in_(sorted(wanted_status)))
        if start is not None:
            query = query.where(ObservationRow.observation_date >= start)
        if end is not None:
            query = query.where(ObservationRow.observation_date <= end)
        if document_id is not None:
            query = query.where(ObservationRow.document_id == document_id)
        with Session(self.engine) as s:
            result = [_observation(r) for r in s.scalars(query)]
        return sorted(result, key=observation_sort_key)

    def list_test_names(self, patient_id: str) -> list[str]:
        with Session(self.engine) as s:
            rows = s.scalars(
                select(ObservationRow.test_name_normalized)
                .where(
                    ObservationRow.patient_id == patient_id,
                    ObservationRow.test_name_normalized.is_not(None),
                )
                .distinct()
            )
            return sorted(rows)
