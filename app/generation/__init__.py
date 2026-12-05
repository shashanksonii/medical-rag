"""Evidence-grounded answer generation: RAG configurations A/B/C (M8) and grounding,
citations and multilingual support (M9)."""

from app.generation.rag import CONFIGURATIONS, RAGAnswer, RAGService, answer_question

__all__ = ["CONFIGURATIONS", "RAGAnswer", "RAGService", "answer_question"]
