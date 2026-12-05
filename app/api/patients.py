"""Patients, report upload, stored observations and trends (Milestones 4-5)."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.deps import get_repo, require_patient
from app.database.errors import AlreadyExistsError, DuplicateDocumentError, NotFoundError
from app.database.records import DocumentRecord, PatientRecord
from app.database.repository import Repository
from app.extraction.schemas import Observation, ValidationStatus
from app.ingestion import errors as ingestion_errors
from app.longitudinal import PatientTrends, analyse_patient
from app.pipeline import ProcessedReport, process_report

router = APIRouter(prefix="/patients", tags=["patients"])
Repo = Annotated[Repository, Depends(get_repo)]

_INGESTION_STATUS = {
    ingestion_errors.UnsupportedFileTypeError: 415,
    ingestion_errors.FileTooLargeError: 413,
    ingestion_errors.TooManyPagesError: 413,
    ingestion_errors.OCRUnavailableError: 503,
}


class PatientCreate(BaseModel):
    patient_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$", examples=["P101"])
    display_name: str | None = Field(
        default=None, max_length=200, description="Optional pseudonymous label, never a real name"
    )


class DocumentDetail(BaseModel):
    document: DocumentRecord
    observations: list[Observation]


@router.post(
    "",
    response_model=PatientRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Register a (synthetic or de-identified) patient",
)
def create_patient(body: PatientCreate, repo: Repo) -> PatientRecord:
    try:
        return repo.add_patient(body.patient_id, body.display_name)
    except AlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("", response_model=list[PatientRecord], summary="List patients")
def list_patients(repo: Repo) -> list[PatientRecord]:
    return repo.list_patients()


@router.get("/{patient_id}", response_model=PatientRecord, summary="Get one patient")
def get_patient(patient_id: str, repo: Repo) -> PatientRecord:
    return require_patient(repo, patient_id)


@router.post(
    "/{patient_id}/reports",
    response_model=ProcessedReport,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a report (PDF, JPG or PNG): ingest, extract, validate and store",
)
async def upload_report(
    patient_id: str,
    request: Request,
    repo: Repo,
    file: Annotated[UploadFile, File(description="PDF, JPG or PNG laboratory report")],
) -> ProcessedReport:
    require_patient(repo, patient_id)
    settings = request.app.state.settings
    limit = settings.ingestion_max_file_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="The file is larger than the upload limit.")
    try:
        # OCR is slow and blocking, so it runs outside the event loop.
        return await run_in_threadpool(
            process_report, data, file.filename or "upload", patient_id, repo, settings=settings
        )
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=409,
            detail={"message": str(exc), "existing_document_id": exc.existing_document_id},
        ) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ingestion_errors.IngestionError as exc:
        code = next((s for cls, s in _INGESTION_STATUS.items() if isinstance(exc, cls)), 400)
        raise HTTPException(
            status_code=code, detail={"code": exc.code, "message": str(exc)}
        ) from exc


@router.get(
    "/{patient_id}/reports", response_model=list[DocumentRecord], summary="List a patient's reports"
)
def list_reports(patient_id: str, repo: Repo) -> list[DocumentRecord]:
    require_patient(repo, patient_id)
    return repo.list_documents(patient_id)


@router.get(
    "/{patient_id}/reports/{document_id}",
    response_model=DocumentDetail,
    summary="One report with all its observations (any status)",
)
def get_report(patient_id: str, document_id: str, repo: Repo) -> DocumentDetail:
    require_patient(repo, patient_id)
    document = repo.get_document(patient_id, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Report not found for this patient")
    return DocumentDetail(
        document=document,
        observations=repo.list_observations(patient_id, document_id=document_id),
    )


@router.delete(
    "/{patient_id}/reports/{document_id}",
    status_code=204,
    summary="Delete a report and its observations",
)
def delete_report(patient_id: str, document_id: str, repo: Repo) -> None:
    require_patient(repo, patient_id)
    try:
        repo.delete_document(patient_id, document_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/{patient_id}/observations",
    response_model=list[Observation],
    summary="Stored observations, filtered by test, status and date",
)
def list_observations(
    patient_id: str,
    repo: Repo,
    test: Annotated[list[str] | None, Query(description="Standard test name(s)")] = None,
    status_filter: Annotated[list[ValidationStatus] | None, Query(alias="status")] = None,
    start: date | None = None,
    end: date | None = None,
) -> list[Observation]:
    require_patient(repo, patient_id)
    return repo.list_observations(
        patient_id,
        test_names=test,
        statuses=[s.value for s in status_filter] if status_filter else None,
        start=start,
        end=end,
    )


@router.get(
    "/{patient_id}/trends",
    response_model=PatientTrends,
    summary="Descriptive trends of valid, dated observations",
)
def get_trends(
    patient_id: str,
    request: Request,
    repo: Repo,
    test: Annotated[list[str] | None, Query(description="Limit to these test names")] = None,
) -> PatientTrends:
    require_patient(repo, patient_id)
    return analyse_patient(
        patient_id,
        repo.list_observations(patient_id),
        tests=test,
        stable_tolerance=request.app.state.settings.trend_stable_tolerance,
    )
