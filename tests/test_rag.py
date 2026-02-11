"""Tests for the knowledge base / RAG module."""

import tempfile

import pytest

from src.config import Config
from src.knowledge.ingest import chunk_markdown
from src.knowledge.rag import KnowledgeBase


@pytest.fixture
def temp_config(tmp_path):
    """Config pointing to a temporary ChromaDB directory."""
    return Config(
        anthropic_api_key="test",
        deepgram_api_key="test",
        cartesia_api_key="test",
        daily_api_key="test",
        chroma_persist_dir=str(tmp_path / "chromadb"),
        chroma_collection="test_kb",
    )


@pytest.fixture
def kb(temp_config):
    return KnowledgeBase(temp_config)


class TestChunking:
    def test_chunk_by_sections(self):
        text = "## Q1\nAnswer 1.\n\n## Q2\nAnswer 2."
        chunks = chunk_markdown(text)
        assert len(chunks) == 2
        assert "Q1" in chunks[0]
        assert "Q2" in chunks[1]

    def test_long_section_split(self):
        # A section longer than 500 chars should be split
        long_text = "## Title\n\n" + ("Word " * 200) + "\n\n" + ("More " * 200)
        chunks = chunk_markdown(long_text, max_chunk_size=500)
        assert len(chunks) >= 2

    def test_empty_text(self):
        assert chunk_markdown("") == []

    def test_single_short_section(self):
        chunks = chunk_markdown("## Hello\nWorld")
        assert len(chunks) == 1


class TestKnowledgeBase:
    def test_empty_retrieval(self, kb):
        results = kb.retrieve("anything")
        assert results == []
        assert kb.count == 0

    def test_add_and_retrieve(self, kb):
        kb.add_chunks([
            "Central is a bookkeeping service for startups.",
            "Puzzle is used for accounting and bookkeeping.",
            "Rho is used for banking and expenses.",
        ])
        assert kb.count == 3

        results = kb.retrieve("bookkeeping service", top_k=2)
        assert len(results) == 2
        # The most relevant chunk should mention bookkeeping
        assert any("bookkeeping" in r.lower() for r in results)

    def test_retrieve_with_metadata(self, kb):
        kb.add_chunks(
            ["Test chunk about Carta cap table management."],
            metadatas=[{"source": "faq.md"}],
        )
        results = kb.retrieve("cap table")
        assert len(results) == 1
        assert "Carta" in results[0]
