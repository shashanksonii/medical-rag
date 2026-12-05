"""One contract, every storage backend (Milestone 4).

* ``memory``   - always runs
* ``sqlite``   - runs when SQLAlchemy is installed
* ``postgres`` - runs when MEDRAG_TEST_POSTGRES_URL is set, e.g.
  postgresql+psycopg://medrag:medrag@localhost:5432/medrag_test (tables are recreated!)
"""

from __future__ import annotations

import os
from datetime import date

import pytest

from app.database import (
    AlreadyExistsError,
    DuplicateDocumentError,
    InMemoryRepository,
    NotFoundError,
)
from app.database.records import DocumentRecord
from app.database.repository import utcnow
from app.extraction.service import extract_observations
from app.synthetic.histories import seed_repository
from app.synthetic.textdoc import text_document


def _sql_repo(url: str):
    pytest.importorskip("sqlalchemy")
    from app.database.models import Base
    from app.database.sql import SqlAlchemyRepository

    repo = SqlAlchemyRepository.from_url(url)
    Base.metadata.drop_all(repo.engine)
    Base.metadata.create_all(repo.engine)
    return repo


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def repo(request, tmp_path):
    if request.param == "memory":
        return InMemoryRepository()
    if request.param == "sqlite":
        return _sql_repo(f"sqlite:///{tmp_path / 'test.db'}")
    url = os.environ.get("MEDRAG_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("MEDRAG_TEST_POSTGRES_URL not set")
    return _sql_repo(url)


def _doc(doc_id: str, patient_id: str, lines: list[str]):
    doc = text_document(lines, document_id=doc_id, patient_id=patient_id)
    result = extract_observations(doc)
    return DocumentRecord.from_pipeline(doc, result, utcnow()), result.observations


LINES = [
    "Patient ID: P001",
    "Collection Date: 12/08/2026",
    "Test  Result  Unit  Reference Range",
    "Hemoglobin  13.2  g/dL  12.0 - 16.0",
    "Glucose  105 H  mg/dL  70 - 99",
]


def test_patients_round_trip(repo):
    repo.add_patient("P001", "Synthetic one")
    with pytest.raises(AlreadyExistsError):
        repo.add_patient("P001")
    got = repo.get_patient("P001")
    assert got is not None and got.display_name == "Synthetic one"
    assert repo.get_patient("NOPE") is None
    repo.add_patient("P000")
    assert [p.patient_id for p in repo.list_patients()] == ["P000", "P001"]


def test_patient_id_is_validated(repo):
    with pytest.raises(ValueError):
        repo.add_patient("bad id with spaces")


def test_document_and_observations_round_trip(repo):
    repo.add_patient("P001")
    record, observations = _doc("DOC-1", "P001", LINES)
    repo.add_document(record, observations)

    stored = repo.get_document("P001", "DOC-1")
    assert stored is not None
    assert stored.observation_date == date(2026, 8, 12)
    assert stored.status_counts["valid"] == 2

    obs = repo.list_observations("P001")
    assert [o.model_dump() for o in obs] == [o.model_dump() for o in observations]
    glucose = repo.list_observations("P001", test_names=["glucose"])
    assert len(glucose) == 1 and glucose[0].abnormal_flag_as_printed == "H"
    assert glucose[0].evidence_snippet == "Glucose  105 H  mg/dL  70 - 99"
    assert repo.list_test_names("P001") == ["glucose", "hemoglobin"]


def test_document_requires_existing_patient(repo):
    record, observations = _doc("DOC-1", "P001", LINES)
    with pytest.raises(NotFoundError):
        repo.add_document(record, observations)


def test_same_file_twice_is_rejected(repo):
    repo.add_patient("P001")
    record, observations = _doc("DOC-1", "P001", LINES)
    repo.add_document(record, observations)
    copy = record.model_copy(update={"document_id": "DOC-2"})
    moved = [
        o.model_copy(update={"document_id": "DOC-2", "observation_id": "X" + o.observation_id})
        for o in observations
    ]
    with pytest.raises(DuplicateDocumentError) as err:
        repo.add_document(copy, moved)
    assert err.value.existing_document_id == "DOC-1"


def test_observations_of_another_patient_are_refused(repo):
    repo.add_patient("P001")
    repo.add_patient("P002")
    record, observations = _doc("DOC-1", "P001", LINES)
    with pytest.raises(ValueError):
        repo.add_document(record.model_copy(update={"patient_id": "P002"}), observations)


def test_patient_isolation(repo):
    seed_repository(repo)
    for pid in ("P101", "P105"):
        assert {o.patient_id for o in repo.list_observations(pid)} == {pid}
    assert repo.get_document("P105", "DOC-P101-01") is None
    with pytest.raises(NotFoundError):
        repo.delete_document("P105", "DOC-P101-01")


def test_filters_and_order(repo):
    seed_repository(repo)
    hb = repo.list_observations("P101", test_names=["hemoglobin"], statuses=["valid"])
    assert [o.value for o in hb] == [10.8, 11.4, 12.6, 13.2]
    in_2025 = repo.list_observations(
        "P101", test_names=["hemoglobin"], start=date(2025, 1, 1), end=date(2025, 12, 31)
    )
    assert len(in_2025) == 3
    review = repo.list_observations("P104", statuses=["needs_review"])
    assert len(review) == 1 and "missing_date" in review[0].flags
    with pytest.raises(ValueError):
        repo.list_observations("P104", statuses=["unknown"])


def test_delete_document_removes_its_observations(repo):
    seed_repository(repo)
    before = len(repo.list_observations("P101"))
    repo.delete_document("P101", "DOC-P101-01")
    assert len(repo.list_observations("P101")) == before - 3
    assert repo.get_document("P101", "DOC-P101-01") is None
