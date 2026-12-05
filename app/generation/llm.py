"""Language-model backends.

* ``OllamaLLM`` - the real one: a local model served by Ollama (default llama3.1:8b).
  It uses LangChain's ``ChatOllama`` when ``langchain-ollama`` is installed, and Ollama's
  HTTP chat API directly otherwise (same request, same settings).
* ``ExtractiveLLM`` - an offline stand-in for tests and demos without Ollama. It does
  not generate language: it restates the top evidence sentences with their citations,
  framed in the question's language. It is deterministic and cannot hallucinate, so it
  checks the pipeline, but its answers are not research results.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from app.generation.language import ABSTAIN, SECTION_HEADERS, text
from app.retrieval.schemas import Evidence

if TYPE_CHECKING:
    from app.core.config import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class GenerationRequest:
    system: str
    user: str
    evidence: list[Evidence]  # numbered (citation set)
    language: str
    configuration: str


class LLM(Protocol):
    name: str

    def generate(self, request: GenerationRequest) -> str: ...


class OllamaLLM:
    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout: int = 180,
        use_langchain: bool | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"ollama:{model}"
        self._chat = None
        if use_langchain is not False:
            try:
                from langchain_ollama import ChatOllama

                self._chat = ChatOllama(
                    model=model, base_url=self.base_url, temperature=temperature, seed=42
                )
            except ImportError:
                if use_langchain:
                    raise
        self.via = "langchain" if self._chat is not None else "http"

    def generate(self, request: GenerationRequest) -> str:
        if self._chat is not None:  # pragma: no cover - needs langchain + a running Ollama
            from langchain_core.messages import HumanMessage, SystemMessage

            try:
                reply = self._chat.invoke(
                    [SystemMessage(content=request.system), HumanMessage(content=request.user)]
                )
            except Exception as exc:
                raise LLMError(f"Ollama request failed: {exc}") from exc
            return str(reply.content).strip()
        return self._http(request)

    def _http(self, request: GenerationRequest) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": 42},
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url}. Is `ollama serve` running and "
                f"has `ollama pull {self.model}` been done? ({exc})"
            ) from exc
        content = (payload.get("message") or {}).get("content")
        if not isinstance(content, str):
            raise LLMError("Unexpected response from Ollama.")
        return content.strip()


def _headline(item: Evidence) -> str:
    """The first, most informative sentence of an evidence item."""
    body = item.text
    if item.kind == "R":
        body = body.split(" Source line:")[0].split(" All values:")[0]
        body = re.sub(r"^Trend of [^:]+:\s*", "", body)
        body = body.split(" The latest value")[0] if len(body) > 260 else body
    else:
        body = body.split(":", 1)[1].strip() if ":" in body else body
        body = re.split(r"(?<=[.!?])\s+", body)[0]
    body = body.strip()
    return body if body.endswith(".") else body + "."


def _cite_each(passage: str, citation: str | None) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", passage) if p.strip()]
    return " ".join(f"{p.rstrip('.!?')} [{citation}]." for p in parts)


class ExtractiveLLM:
    """Deterministic stand-in: restates evidence with citations. Not a language model."""

    name = "extractive-standin"

    def __init__(self, max_records: int = 2, max_knowledge: int = 2) -> None:
        self.max_records = max_records
        self.max_knowledge = max_knowledge

    def generate(self, request: GenerationRequest) -> str:
        records = [e for e in request.evidence if e.kind == "R"][: self.max_records]
        knowledge = [e for e in request.evidence if e.kind == "K"][: self.max_knowledge]
        if not records and not knowledge:
            return text(ABSTAIN, request.language)
        lines = []
        if records:
            if knowledge:
                lines.append(text(SECTION_HEADERS["records"], request.language))
            lines.extend(_cite_each(_headline(e), e.citation) for e in records)
        if knowledge:
            if records:
                lines.append(text(SECTION_HEADERS["knowledge"], request.language))
            lines.extend(_cite_each(_headline(e), e.citation) for e in knowledge)
        return "\n".join(lines)


def get_llm(settings: Settings) -> LLM:
    if settings.llm_backend == "extractive":
        return ExtractiveLLM()
    return OllamaLLM(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )
