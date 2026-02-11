"""Ingest markdown documents into ChromaDB for RAG retrieval.

Usage:
    python -m src.knowledge.ingest [--docs-dir src/knowledge/docs]
"""

import argparse
import re
from pathlib import Path

from src.config import load_config
from src.knowledge.rag import KnowledgeBase


def chunk_markdown(text: str, max_chunk_size: int = 500) -> list[str]:
    """Split markdown into chunks by heading sections.

    Each section (## heading + body) becomes one chunk. If a section exceeds
    max_chunk_size characters, it is split at paragraph boundaries.
    """
    sections = re.split(r"\n(?=## )", text)
    chunks: list[str] = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        if len(section) <= max_chunk_size:
            chunks.append(section)
        else:
            paragraphs = section.split("\n\n")
            current = ""
            for para in paragraphs:
                if current and len(current) + len(para) + 2 > max_chunk_size:
                    chunks.append(current.strip())
                    current = para
                else:
                    current = f"{current}\n\n{para}" if current else para
            if current.strip():
                chunks.append(current.strip())

    return chunks


def ingest_directory(docs_dir: Path, kb: KnowledgeBase) -> int:
    """Ingest all .md files from a directory. Returns number of chunks added."""
    total = 0
    for md_file in sorted(docs_dir.glob("**/*.md")):
        text = md_file.read_text(encoding="utf-8")
        chunks = chunk_markdown(text)
        metadatas = [{"source": md_file.name, "chunk_index": i} for i in range(len(chunks))]
        kb.add_chunks(chunks, metadatas)
        total += len(chunks)
        print(f"  {md_file.name}: {len(chunks)} chunks")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest docs into ChromaDB")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("src/knowledge/docs"),
        help="Directory containing markdown documents",
    )
    args = parser.parse_args()

    config = load_config()
    kb = KnowledgeBase(config)

    print(f"Ingesting from {args.docs_dir} ...")
    count = ingest_directory(args.docs_dir, kb)
    print(f"Done. {count} chunks ingested. Total in KB: {kb.count}")


if __name__ == "__main__":
    main()
