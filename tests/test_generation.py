"""Milestones 8-9: configurations, prompts, citations, abstention, languages, Ollama client."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.database import InMemoryRepository
from app.generation.citations import citations_in, is_abstention, verify_answer
from app.generation.language import ABSTAIN
from app.generation.llm import ExtractiveLLM, GenerationRequest, LLMError, OllamaLLM
from app.generation.prompts import build_system_prompt, build_user_prompt, number_evidence
from app.generation.rag import RAGService, answer_question
from app.retrieval import KnowledgeRetriever
from app.retrieval.chunking import load_corpus
from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.schemas import Evidence
from app.synthetic.histories import seed_repository


class ScriptedLLM:
    """Returns a fixed answer and records the prompts it was given."""

    name = "scripted"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> str:
        self.requests.append(request)
        return self.reply


@pytest.fixture(scope="module")
def parts(settings_module):
    embedder = HashingEmbedder()
    repo = InMemoryRepository()
    seed_repository(repo)
    knowledge = KnowledgeRetriever.build(load_corpus(settings_module.knowledge_dir), embedder)
    return repo, knowledge, embedder


@pytest.fixture(scope="module")
def settings_module():
    from app.core.config import Settings

    return Settings(_env_file=None)


def service(parts, llm=None):
    repo, knowledge, embedder = parts
    return RAGService(repo, knowledge, llm or ExtractiveLLM(), embedder)


# --- configurations -----------------------------------------------------------------
@pytest.mark.parametrize(
    "config, kinds", [("general", {"K"}), ("patient", {"R"}), ("dual", {"R", "K"})]
)
def test_each_configuration_uses_only_its_evidence(parts, config, kinds):
    answer = service(parts).answer(
        "My haemoglobin rose from 10.8 to 13.2. What does that mean?", "P101", config
    )
    assert not answer.abstained
    assert {e.kind for e in answer.evidence} == kinds
    assert {c.kind for c in answer.citations} <= kinds
    assert answer.configuration == config


def test_dual_keeps_records_and_knowledge_apart(parts):
    text = service(parts).answer("How has my haemoglobin changed?", "P101", "dual").answer
    assert text.index("From your reports:") < text.index("General medical information:")
    assert text.index("[R1]") < text.index("[K1]")


def test_shared_interface(parts):
    svc = service(parts)
    result = answer_question("What is my latest TSH?", "P103", "patient", service=svc)
    assert "3" in result.answer and result.citations[0].kind == "R"
    assert result.citations[0].source.startswith("DOC-P103-03, page 1, line")


def test_bad_arguments(parts):
    svc = service(parts)
    with pytest.raises(ValueError):
        svc.answer("x", "P101", "hybrid")
    with pytest.raises(ValueError):
        svc.answer("   ", "P101", "dual")
    with pytest.raises(ValueError):
        svc.answer("What is my Hb?", None, "patient")
    assert not svc.answer("What does haemoglobin do?", None, "general").abstained


def test_patient_isolation_in_answers(parts):
    answer = service(parts).answer("What is my haemoglobin trend?", "P105", "patient")
    assert {e.patient_id for e in answer.evidence} == {"P105"}
    assert "16.4" in answer.answer and "13.2" not in answer.answer


# --- abstention ---------------------------------------------------------------------
def test_no_evidence_abstains_without_calling_the_model(parts):
    llm = ScriptedLLM("should not be used")
    answer = service(parts, llm).answer("What was my vitamin D level in 2019?", "P103", "patient")
    assert answer.abstained and answer.abstention_reason == "no_patient_records"
    assert llm.requests == []


@pytest.mark.parametrize("config", ["general", "dual"])
def test_personal_value_question_needs_records(parts, config):
    answer = service(parts).answer("What was my vitamin D level in 2019?", "P103", config)
    assert answer.abstained and is_abstention(answer.answer)


def test_unrelated_question_abstains(parts):
    answer = service(parts).answer("What is the capital of France?", "P101", "dual")
    assert answer.abstained and answer.abstention_reason == "no_evidence"


def test_ungrounded_model_answer_is_withheld(parts):
    llm = ScriptedLLM("Your haemoglobin is 9.1 g/dL and you need iron tablets.")
    answer = service(parts, llm).answer("What is my latest haemoglobin?", "P101", "patient")
    assert answer.abstained and answer.abstention_reason == "unsupported_answer"
    assert "9.1" not in answer.answer and answer.raw_answer.startswith("Your haemoglobin")


def test_citation_to_missing_or_forbidden_evidence_is_withheld(parts):
    fake = service(parts, ScriptedLLM("Your value was 13.2 g/dL [R9]."))
    assert fake.answer("What is my latest Hb?", "P101", "patient").abstention_reason == (
        "unsupported_answer"
    )
    forbidden = service(parts, ScriptedLLM("Haemoglobin carries oxygen [R1]."))
    result = forbidden.answer("What does haemoglobin do?", "P101", "general")
    assert result.abstained and result.verification["invalid_citations"] == ["R1"]


def test_wrong_number_is_reported(parts):
    llm = ScriptedLLM("Your latest haemoglobin was 13.5 g/dL on 2026-05-18 [R1].")
    answer = service(parts, llm).answer("What is my latest haemoglobin?", "P101", "patient")
    assert not answer.abstained
    assert answer.verification["unsupported_numbers"] == ["13.5"]
    assert any("13.5" in w for w in answer.warnings)


def test_model_abstention_is_normalised(parts):
    llm = ScriptedLLM(ABSTAIN["en"])
    answer = service(parts, llm).answer("What is my latest haemoglobin?", "P101", "patient")
    assert answer.abstained and answer.abstention_reason == "model_abstained"


# --- languages ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "question, language",
    [
        ("How has my haemoglobin changed?", "en"),
        ("Mera Hb kaise badla hai?", "hinglish"),
        ("मेरा हीमोग्लोबिन कैसे बदला?", "hi"),
    ],
)
def test_language_flows_through(parts, question, language):
    llm = ScriptedLLM("Haemoglobin rose to 13.2 g/dL [R1].")
    answer = service(parts, llm).answer(question, "P101", "patient")
    assert answer.language == language
    assert {"en": "English", "hi": "Devanagari", "hinglish": "Hinglish"}[language] in (
        llm.requests[0].system
    )
    assert answer.disclaimer and answer.retrieval["tests"] == ["hemoglobin"]


def test_abstention_in_hindi_and_hinglish(parts):
    svc = service(parts)
    hi = svc.answer("2019 में मेरा विटामिन डी कितना था?", "P103", "patient")
    hinglish = svc.answer("2019 mein mera vitamin D kitna tha?", "P103", "patient")
    assert hi.answer.startswith(ABSTAIN["hi"])
    assert hinglish.answer.startswith(ABSTAIN["hinglish"])


# --- prompts and citation checking --------------------------------------------------
def test_prompts():
    ev = number_evidence(
        [
            Evidence(kind="R", evidence_id="o1", text="hemoglobin was 13.2 g/dL"),
            Evidence(kind="K", evidence_id="k1", text="Haemoglobin carries oxygen."),
            Evidence(kind="R", evidence_id="o2", text="hemoglobin was 12.6 g/dL"),
        ]
    )
    assert [e.citation for e in ev] == ["R1", "K1", "R2"]
    user = build_user_prompt("Q?", ev)
    assert "PATIENT RECORDS:\n[R1]" in user and "GENERAL MEDICAL KNOWLEDGE:\n[K1]" in user
    system = build_system_prompt("general", "hi")
    assert "ONLY general medical knowledge" in system and ABSTAIN["hi"] in system


def test_citation_parsing_and_numbers():
    assert citations_in("a [R1, K2] b [R1][K3]") == ["R1", "K2", "K3"]
    ev = number_evidence(
        [Evidence(kind="R", evidence_id="o", text="Hb was 13.2 g/dL", numbers=[13.2, 12.0, 15.5])]
    )
    ok = verify_answer("Your Hb was 13.2 g/dL (range 12.0 - 15.5) [R1].", ev, "patient")
    assert ok.grounded and ok.unsupported_numbers == [] and ok.uncited_sentences == []
    bad = verify_answer("Your Hb was 14 g/dL [R1]. It is fine and nothing to worry.", ev, "patient")
    assert bad.unsupported_numbers == ["14"] and len(bad.uncited_sentences) == 1
    assert is_abstention(ABSTAIN["hi"]) and not is_abstention("Hb was 13.2 [R1].")


# --- Ollama client ------------------------------------------------------------------
class _FakeOllama(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOllama.seen.append({"path": self.path, "body": body})
        reply = json.dumps({"message": {"role": "assistant", "content": " Hb 13.2 [R1]. "}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply.encode())

    def log_message(self, *args):
        pass


def test_ollama_http_client():
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        llm = OllamaLLM(
            model="llama3.1:8b",
            base_url=f"http://127.0.0.1:{server.server_port}",
            use_langchain=False,
        )
        out = llm.generate(GenerationRequest("SYS", "USER", [], "en", "patient"))
    finally:
        server.shutdown()
    assert out == "Hb 13.2 [R1]."
    sent = _FakeOllama.seen[-1]
    assert sent["path"] == "/api/chat" and sent["body"]["model"] == "llama3.1:8b"
    assert sent["body"]["options"]["temperature"] == 0.0 and sent["body"]["stream"] is False
    assert [m["role"] for m in sent["body"]["messages"]] == ["system", "user"]


def test_ollama_unreachable_gives_a_clear_error():
    llm = OllamaLLM(base_url="http://127.0.0.1:9", timeout=5, use_langchain=False)
    with pytest.raises(LLMError, match="ollama serve"):
        llm.generate(GenerationRequest("s", "u", [], "en", "general"))
