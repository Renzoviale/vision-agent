import chromadb

from src.config import Config


class KnowledgeBase:
    """Retrieval-augmented generation over company onboarding docs."""

    def __init__(self, config: Config):
        self._client = chromadb.PersistentClient(path=config.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=config.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        """Return the top-k most relevant text chunks for a query."""
        if self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, self._collection.count()),
        )
        documents = results.get("documents")
        if documents and documents[0]:
            return documents[0]
        return []

    def add_chunks(self, chunks: list[str], metadatas: list[dict] | None = None) -> None:
        """Add text chunks to the knowledge base."""
        if not chunks:
            return
        ids = [f"chunk_{self._collection.count() + i}" for i in range(len(chunks))]
        # ChromaDB rejects empty dicts — use None for chunks without metadata
        resolved_metadatas: list[dict] | None = None
        if metadatas:
            resolved_metadatas = [m if m else None for m in metadatas]

        kwargs: dict = {"documents": chunks, "ids": ids}
        if resolved_metadatas:
            kwargs["metadatas"] = resolved_metadatas
        self._collection.add(**kwargs)
