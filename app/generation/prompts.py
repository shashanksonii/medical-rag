"""Prompts for the three RAG configurations (Milestones 8-9).

The same rules are used for every configuration; only the allowed evidence differs.
That keeps the comparison between A, B and C fair (same model, same instructions).
"""

from __future__ import annotations

from app.generation.language import ABSTAIN, LANGUAGE_INSTRUCTIONS
from app.retrieval.schemas import Evidence

CONFIG_DESCRIPTIONS = {
    "general": "You may use ONLY general medical knowledge passages, cited as [K1], [K2], ... "
    "You cannot see the person's own reports, so never state or guess their values.",
    "patient": "You may use ONLY the person's own records, cited as [R1], [R2], ... "
    "You have no general medical reference, so describe the values and how they changed, "
    "and do not explain medical meaning beyond what the records say.",
    "dual": "You may use the person's own records, cited as [R1], [R2], ..., AND general "
    "medical knowledge passages, cited as [K1], [K2], ... Keep the two apart: first say what "
    "the person's records show (with [R] citations), then give general information "
    "(with [K] citations). Never present general information as a fact about this person.",
}

SYSTEM_TEMPLATE = """You are a careful medical-information assistant for a research prototype.
You explain laboratory results; you do not diagnose and you do not recommend treatment.

Evidence rules:
- {config_rule}
- Use only the evidence provided below. Do not use outside knowledge.
- Put the citation in square brackets right after every sentence that uses evidence, for
  example "Your haemoglobin was 13.2 g/dL on 2026-05-18 [R1]."
- Copy every number, unit and date exactly as written in the evidence. Never calculate a
  new value, convert units or invent a reference range.
- A reference range or H/L flag belongs to the report it was printed on.
- If the evidence does not answer the question, reply with exactly this sentence and
  nothing else: "{abstain}"
- Do not give a diagnosis, medicine names, doses or treatment plans. You may suggest
  discussing results with a doctor.
- Be brief: at most 5 sentences.

Language: {language_rule}"""


def number_evidence(evidence: list[Evidence]) -> list[Evidence]:
    """Assign citation labels R1.., K1.. in order (returns copies)."""
    counters = {"R": 0, "K": 0}
    out = []
    for item in evidence:
        counters[item.kind] += 1
        out.append(item.model_copy(update={"citation": f"{item.kind}{counters[item.kind]}"}))
    return out


def build_system_prompt(configuration: str, language: str) -> str:
    return SYSTEM_TEMPLATE.format(
        config_rule=CONFIG_DESCRIPTIONS[configuration],
        abstain=ABSTAIN.get(language, ABSTAIN["en"]),
        language_rule=LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en"]),
    )


def build_user_prompt(question: str, evidence: list[Evidence]) -> str:
    records = [e for e in evidence if e.kind == "R"]
    knowledge = [e for e in evidence if e.kind == "K"]
    parts = []
    if records:
        parts.append("PATIENT RECORDS:")
        parts.extend(f"[{e.citation}] {e.text}" for e in records)
    if knowledge:
        parts.append("GENERAL MEDICAL KNOWLEDGE:")
        parts.extend(f"[{e.citation}] {e.text}" for e in knowledge)
    if not parts:
        parts.append("(no evidence)")
    parts.append(f"\nQUESTION: {question}\nANSWER (with citations):")
    return "\n".join(parts)
