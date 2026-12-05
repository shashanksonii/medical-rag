"""Build (or rebuild) the knowledge-base index and try a search.

python -m scripts.build_knowledge_index
python -m scripts.build_knowledge_index --rebuild --query "What does HbA1c show?"
"""

from __future__ import annotations

import argparse
import sys

from app.core.config import get_settings
from app.retrieval.knowledge import KnowledgeRetriever
from app.retrieval.query import analyse_query


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--query", default="What does haemoglobin do in the body?")
    args = parser.parse_args(argv)
    settings = get_settings()
    retriever = KnowledgeRetriever.from_settings(settings, rebuild=args.rebuild)
    print(
        f"{len(retriever.chunks)} chunks from {settings.knowledge_dir} | embedder: "
        f"{retriever.embedder.name} | index: {retriever.index.name}"
    )
    print(f"\nQuery: {args.query}")
    for hit in retriever.search(analyse_query(args.query).expanded, settings.retrieval_top_k):
        print(f"  {hit.score:.3f}  {hit.evidence_id:<28} {hit.text[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
