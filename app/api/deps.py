"""Shared FastAPI dependencies: the repository and the RAG service live on app.state."""

from __future__ import annotations

from fastapi import HTTPException, Request

from app.database.records import PatientRecord
from app.database.repository import Repository


def get_repo(request: Request) -> Repository:
    return request.app.state.repository


def get_rag(request: Request):
    state = request.app.state
    if getattr(state, "rag", None) is None:
        from app.generation.rag import RAGService

        # Built on first use: loading the embedding model and index takes a few seconds.
        state.rag = RAGService.from_settings(state.settings, repo=state.repository)
    return state.rag


def require_patient(repo: Repository, patient_id: str) -> PatientRecord:
    patient = repo.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")
    return patient
