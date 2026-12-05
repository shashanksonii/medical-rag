"""The synthetic longitudinal histories extract exactly as designed."""

from __future__ import annotations

import pytest

from app.extraction.normalizer import normalize_test_name
from app.synthetic.histories import PATIENTS, build_documents


@pytest.mark.parametrize(
    "label", ["Vitamin D (25-OH)", "Vitamin D 25-Hydroxy", "Vitamin D Total", "Vitamin D3"]
)
def test_common_vitamin_d_labels_are_recognised(label):
    assert normalize_test_name(label) == "vitamin_d"


def test_every_synthetic_row_is_extracted_and_recognised():
    results = build_documents()
    assert len(results) == sum(len(p.visits) for p in PATIENTS)
    for patient, doc, result in results:
        visit = patient.visits[int(doc.document_id[-2:]) - 1]
        assert len(result.observations) == len(visit.rows), doc.document_id
        assert all(o.test_name_normalized for o in result.observations), doc.document_id
        assert all(o.patient_id == patient.patient_id for o in result.observations)


def test_only_the_undated_report_needs_review():
    for _patient, doc, result in build_documents():
        counts = result.count_by_status()
        if doc.document_id == "DOC-P104-02":
            assert counts == {"valid": 0, "needs_review": 1, "invalid": 0}
        else:
            assert counts["needs_review"] == counts["invalid"] == 0, doc.document_id


def test_seeding_twice_can_skip_existing_reports():
    from app.database import AlreadyExistsError, DuplicateDocumentError, InMemoryRepository
    from app.synthetic.histories import seed_repository

    repo = InMemoryRepository()
    assert seed_repository(repo) == 15
    assert seed_repository(repo, skip_existing=True) == 0
    with pytest.raises((AlreadyExistsError, DuplicateDocumentError)):
        seed_repository(repo)
