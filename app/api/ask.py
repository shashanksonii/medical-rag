"""Question answering with the three RAG configurations (Milestones 8-9)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.deps import get_rag
from app.generation.llm import LLMError
from app.generation.rag import RAGAnswer

router = APIRouter(tags=["questions"])


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1, max_length=1000, examples=["Mera haemoglobin kaise badla hai?"]
    )
    patient_id: str | None = Field(default=None, examples=["P101"])
    configuration: Literal["general", "patient", "dual"] = Field(
        default="dual", description="A = general, B = patient, C = dual"
    )
    include_evidence: bool = Field(default=True, description="Return the evidence list")


@router.post("/ask", response_model=RAGAnswer, summary="Ask a question (English/Hindi/Hinglish)")
async def ask(body: AskRequest, rag: Annotated[object, Depends(get_rag)]) -> RAGAnswer:
    if body.configuration != "general" and body.patient_id is None:
        raise HTTPException(status_code=422, detail="patient_id is required for this configuration")
    if body.patient_id is not None and rag.repo.get_patient(body.patient_id) is None:
        raise HTTPException(status_code=404, detail=f"Patient {body.patient_id} not found")
    try:
        answer = await run_in_threadpool(
            rag.answer, body.question, body.patient_id, body.configuration
        )
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not body.include_evidence:
        answer = answer.model_copy(update={"evidence": []})
    return answer
