"""The browser interface (Milestone 11 demo) and two small endpoints it uses.

GET /        -> app/static/index.html (one self-contained page, no build step)
GET /system  -> which model, embedder and database are configured
POST /demo/seed-synthetic -> load the synthetic patients P101-P105 (skips existing reports)
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.deps import get_repo
from app.database.repository import Repository
from app.synthetic.histories import PATIENTS, seed_repository

router = APIRouter()
INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


class SystemInfo(BaseModel):
    llm_backend: str
    llm_model: str
    embedding_backend: str
    embedding_model: str
    database: str
    offline_standins: bool


class SeedResult(BaseModel):
    patients: list[str]
    reports_added: int


@router.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX, media_type="text/html")


@router.get(
    "/system",
    response_model=SystemInfo,
    tags=["system"],
    summary="Configured model, embedder and database type",
)
def system(request: Request) -> SystemInfo:
    s = request.app.state.settings
    url = s.database_url
    database = "memory" if url == "memory" else url.split(":", 1)[0].split("+", 1)[0]
    return SystemInfo(
        llm_backend=s.llm_backend,
        llm_model=s.ollama_model if s.llm_backend == "ollama" else "extractive stand-in",
        embedding_backend=s.embedding_backend,
        embedding_model=s.embedding_model if s.embedding_backend != "hashing" else "hashing",
        database=database,
        offline_standins=s.llm_backend == "extractive" or s.embedding_backend == "hashing",
    )


@router.post(
    "/demo/seed-synthetic",
    response_model=SeedResult,
    tags=["demo"],
    summary="Load the synthetic demo patients P101-P105",
)
def seed(repo: Annotated[Repository, Depends(get_repo)]) -> SeedResult:
    added = seed_repository(repo, skip_existing=True)
    return SeedResult(patients=[p.patient_id for p in PATIENTS], reports_added=added)
