"""Split curated markdown into citable chunks.

Each ``##`` section is chunked separately so a chunk never mixes two topics; long
sections are cut into overlapping word windows. The title and section heading are
prefixed to the chunk text, which helps both retrieval and the model's citation.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.retrieval.schemas import KnowledgeChunk

_HEADING = re.compile(r"^(#{1,2})\s+(.*)$")


def split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    title = ""
    sections: list[tuple[str, list[str]]] = []
    for line in markdown.splitlines():
        m = _HEADING.match(line.strip())
        if m and m.group(1) == "#":
            title = m.group(2).strip()
        elif m:
            sections.append((m.group(2).strip(), []))
        elif line.strip():
            if not sections:
                sections.append(("Overview", []))
            sections[-1][1].append(line.strip())
    return title, [(name, " ".join(body)) for name, body in sections if body]


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if overlap >= size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    if len(words) <= size:
        return [words]
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + size])
        if start + size >= len(words):
            break
    return out


def chunk_markdown(
    markdown: str, source_file: str, *, size: int = 120, overlap: int = 30
) -> list[KnowledgeChunk]:
    title, sections = split_sections(markdown)
    title = title or Path(source_file).stem
    chunks = []
    for section, body in sections:
        for piece in window(body.split(), size, overlap):
            n = len(chunks) + 1
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{source_file}#{n}",
                    source_file=source_file,
                    title=title,
                    section=section,
                    text=f"{title} - {section}: {' '.join(piece)}",
                )
            )
    return chunks


def load_corpus(directory: Path, *, size: int = 120, overlap: int = 30) -> list[KnowledgeChunk]:
    """Chunk every ``*.md`` file except README.md, in a stable (sorted) order."""
    files = sorted(p for p in Path(directory).glob("*.md") if p.name.lower() != "readme.md")
    if not files:
        raise FileNotFoundError(f"No knowledge files (*.md) found in {directory}")
    chunks: list[KnowledgeChunk] = []
    for path in files:
        chunks.extend(
            chunk_markdown(path.read_text(encoding="utf-8"), path.name, size=size, overlap=overlap)
        )
    return chunks
