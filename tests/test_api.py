"""API endpoints for Milestones 4, 5 and 8 (run where FastAPI is installed)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.database import InMemoryRepository  # noqa: E402
from app.main import create_app  # noqa: E402
from app.synthetic.histories import seed_repository  # noqa: E402
from tests import factories as f  # noqa: E402


@pytest.fixture
def seeded(settings):
    repo = InMemoryRepository()
    seed_repository(repo)
    return TestClient(create_app(settings, repository=repo))


def test_patient_crud(client):
    assert client.post("/patients", json={"patient_id": "P001"}).status_code == 201
    assert client.post("/patients", json={"patient_id": "P001"}).status_code == 409
    assert client.post("/patients", json={"patient_id": "bad id"}).status_code == 422
    assert client.get("/patients/P001").json()["patient_id"] == "P001"
    assert client.get("/patients/NOPE").status_code == 404
    assert [p["patient_id"] for p in client.get("/patients").json()] == ["P001"]


def test_upload_digital_pdf(client):
    pytest.importorskip("pymupdf")
    client.post("/patients", json={"patient_id": "P001"})
    pdf = f.make_digital_pdf()
    response = client.post(
        "/patients/P001/reports", files={"file": ("report.pdf", pdf, "application/pdf")}
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["observation_count"] == 4 and body["document"]["source_type"] == "digital_pdf"
    again = client.post(
        "/patients/P001/reports", files={"file": ("copy.pdf", pdf, "application/pdf")}
    )
    assert again.status_code == 409
    assert again.json()["detail"]["existing_document_id"] == body["document"]["document_id"]
    doc_id = body["document"]["document_id"]
    detail = client.get(f"/patients/P001/reports/{doc_id}").json()
    assert len(detail["observations"]) == 4
    assert client.delete(f"/patients/P001/reports/{doc_id}").status_code == 204
    assert client.get("/patients/P001/reports").json() == []


def test_upload_errors(client):
    client.post("/patients", json={"patient_id": "P001"})
    bad = client.post("/patients/P001/reports", files={"file": ("a.txt", b"hello", "text/plain")})
    assert bad.status_code == 415 and bad.json()["detail"]["code"] == "unsupported_file_type"
    missing = client.post("/patients/NOPE/reports", files={"file": ("a.pdf", b"%PDF", "x")})
    assert missing.status_code == 404


def test_observations_and_trends(seeded):
    obs = seeded.get("/patients/P101/observations", params={"test": "hemoglobin"}).json()
    assert [o["value"] for o in obs] == [10.8, 11.4, 12.6, 13.2]
    review = seeded.get("/patients/P104/observations", params={"status": "needs_review"}).json()
    assert len(review) == 1
    trends = seeded.get("/patients/P103/trends").json()
    tsh = next(t for t in trends["trends"] if t["test_name"] == "tsh")
    assert tsh["direction"] == "fluctuating" and "not a diagnosis" in trends["disclaimer"]
    only = seeded.get("/patients/P103/trends", params={"test": "tsh"}).json()
    assert [t["test_name"] for t in only["trends"]] == ["tsh"]


def test_ask(seeded):
    response = seeded.post(
        "/ask",
        json={"question": "Mera Hb kaise badla?", "patient_id": "P101", "configuration": "patient"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["language"] == "hinglish" and body["citations"][0]["kind"] == "R"
    assert (
        seeded.post("/ask", json={"question": "Hb?", "configuration": "patient"}).status_code == 422
    )
    assert seeded.post("/ask", json={"question": "Hb?", "patient_id": "NOPE"}).status_code == 404
    general = seeded.post(
        "/ask",
        json={
            "question": "What does haemoglobin do?",
            "configuration": "general",
            "include_evidence": False,
        },
    )
    assert general.status_code == 200 and general.json()["evidence"] == []


def test_web_ui_and_helpers(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "MedRAG" in page.text and "/ask" in page.text
    info = client.get("/system").json()
    assert info["database"] == "memory" and info["offline_standins"] is True
    first = client.post("/demo/seed-synthetic").json()
    assert first["reports_added"] == 15 and "P101" in first["patients"]
    assert client.post("/demo/seed-synthetic").json()["reports_added"] == 0  # idempotent
    assert len(client.get("/patients").json()) == 5
