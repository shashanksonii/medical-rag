"""The repository contract and the in-memory implementation.

Every query that returns observations takes a ``patient_id`` and filters on it, so no
code path can read one patient's results while answering about another (patient
isolation, required by Milestones 4 and 7).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Protocol

from app.database.errors import AlreadyExistsError, DuplicateDocumentError, NotFoundError
from app.database.records import ALL_STATUSES, DocumentRecord, PatientRecord
from app.extraction.schemas import Observation

if TYPE_CHECKING:
    from app.core.config import Settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _check_statuses(statuses: Iterable[str] | None) -> frozenset[str] | None:
    if statuses is None:
        return None
    wanted = frozenset(str(getattr(s, "value", s)) for s in statuses)
    unknown = wanted - ALL_STATUSES
    if unknown:
        raise ValueError(f"Unknown validation status: {', '.join(sorted(unknown))}")
    return wanted


def observation_sort_key(obs: Observation) -> tuple:
    """Chronological order; undated observations last; ties by document, page, line."""
    return (
        obs.observation_date is None,
        obs.observation_date or date.max,
        obs.document_id,
        obs.source_page,
        obs.source_line_number,
    )


class Repository(Protocol):
    """Storage contract shared by the in-memory and SQLAlchemy implementations."""

    def add_patient(self, patient_id: str, display_name: str | None = None) -> PatientRecord: ...

    def get_patient(self, patient_id: str) -> PatientRecord | None: ...

    def list_patients(self) -> list[PatientRecord]: ...

    def add_document(
        self, document: DocumentRecord, observations: list[Observation]
    ) -> DocumentRecord: ...

    def get_document(self, patient_id: str, document_id: str) -> DocumentRecord | None: ...

    def list_documents(self, patient_id: str) -> list[DocumentRecord]: ...

    def delete_document(self, patient_id: str, document_id: str) -> None: ...

    def list_observations(
        self,
        patient_id: str,
        *,
        test_names: Iterable[str] | None = None,
        statuses: Iterable[str] | None = None,
        start: date | None = None,
        end: date | None = None,
        document_id: str | None = None,
    ) -> list[Observation]: ...

    def list_test_names(self, patient_id: str) -> list[str]: ...


def check_document(document: DocumentRecord, observations: list[Observation]) -> None:
    """Refuse to store observations that do not belong to the document's patient."""
    for obs in observations:
        if obs.document_id != document.document_id:
            raise ValueError("Observation belongs to a different document.")
        if obs.patient_id != document.patient_id:
            raise ValueError("Observation belongs to a different patient.")


def filter_observations(
    observations: Iterable[Observation],
    *,
    test_names: Iterable[str] | None,
    statuses: Iterable[str] | None,
    start: date | None,
    end: date | None,
    document_id: str | None,
) -> list[Observation]:
    wanted_tests = set(test_names) if test_names is not None else None
    wanted_status = _check_statuses(statuses)
    out = []
    for obs in observations:
        if wanted_tests is not None and obs.test_name_normalized not in wanted_tests:
            continue
        if wanted_status is not None and obs.validation_status.value not in wanted_status:
            continue
        if document_id is not None and obs.document_id != document_id:
            continue
        if start is not None and (obs.observation_date is None or obs.observation_date < start):
            continue
        if end is not None and (obs.observation_date is None or obs.observation_date > end):
            continue
        out.append(obs)
    return sorted(out, key=observation_sort_key)


class InMemoryRepository:
    """Thread-safe store kept in process memory (demos and tests)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._patients: dict[str, PatientRecord] = {}
        self._documents: dict[str, DocumentRecord] = {}
        self._observations: dict[str, list[Observation]] = {}  # document_id -> list

    def add_patient(self, patient_id: str, display_name: str | None = None) -> PatientRecord:
        record = PatientRecord(
            patient_id=patient_id, display_name=display_name, created_at=utcnow()
        )
        with self._lock:
            if patient_id in self._patients:
                raise AlreadyExistsError(f"Patient {patient_id} already exists.")
            self._patients[patient_id] = record
        return record.model_copy()

    def get_patient(self, patient_id: str) -> PatientRecord | None:
        with self._lock:
            found = self._patients.get(patient_id)
            return found.model_copy() if found else None

    def list_patients(self) -> list[PatientRecord]:
        with self._lock:
            return [self._patients[k].model_copy() for k in sorted(self._patients)]

    def add_document(
        self, document: DocumentRecord, observations: list[Observation]
    ) -> DocumentRecord:
        check_document(document, observations)
        with self._lock:
            if document.patient_id not in self._patients:
                raise NotFoundError(f"Patient {document.patient_id} does not exist.")
            if document.document_id in self._documents:
                raise AlreadyExistsError(f"Document {document.document_id} already exists.")
            for existing in self._documents.values():
                if (
                    existing.patient_id == document.patient_id
                    and existing.sha256 == document.sha256
                ):
                    raise DuplicateDocumentError(
                        "This file was already uploaded for this patient.", existing.document_id
                    )
            self._documents[document.document_id] = document.model_copy(deep=True)
            self._observations[document.document_id] = [
                o.model_copy(deep=True) for o in observations
            ]
        return document.model_copy(deep=True)

    def get_document(self, patient_id: str, document_id: str) -> DocumentRecord | None:
        with self._lock:
            found = self._documents.get(document_id)
            if found is None or found.patient_id != patient_id:
                return None
            return found.model_copy(deep=True)

    def list_documents(self, patient_id: str) -> list[DocumentRecord]:
        with self._lock:
            docs = [d for d in self._documents.values() if d.patient_id == patient_id]
        docs.sort(key=lambda d: (d.uploaded_at, d.document_id))
        return [d.model_copy(deep=True) for d in docs]

    def delete_document(self, patient_id: str, document_id: str) -> None:
        with self._lock:
            found = self._documents.get(document_id)
            if found is None or found.patient_id != patient_id:
                raise NotFoundError(f"Document {document_id} not found for this patient.")
            del self._documents[document_id]
            self._observations.pop(document_id, None)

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
        with self._lock:
            pool = [
                o.model_copy(deep=True)
                for doc_id, obs in self._observations.items()
                if self._documents[doc_id].patient_id == patient_id
                for o in obs
            ]
        return filter_observations(
            pool,
            test_names=test_names,
            statuses=statuses,
            start=start,
            end=end,
            document_id=document_id,
        )

    def list_test_names(self, patient_id: str) -> list[str]:
        names = {
            o.test_name_normalized
            for o in self.list_observations(patient_id)
            if o.test_name_normalized
        }
        return sorted(names)


def get_repository(settings: Settings) -> Repository:
    """Build the repository named by ``settings.database_url``."""
    url = settings.database_url.strip()
    if url == "memory":
        return InMemoryRepository()
    from app.database.sql import SqlAlchemyRepository  # needs SQLAlchemy installed

    return SqlAlchemyRepository.from_url(url, echo=settings.database_echo)
