"""
Vector Store & Retrieval Module
Manages ChromaDB vector store for semantic search over banking documents.
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


class BankingRetriever:
    """
    Semantic retrieval engine for banking documents.
    Uses multilingual embeddings for Turkish language support.
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        top_k: int = 5,
    ):
        self.persist_dir = persist_dir
        self.top_k = top_k

        # Multilingual embeddings (supports Turkish)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vectorstore: Optional[Chroma] = None

    def build_index(self, documents: list[Document]):
        """Build vector store from document chunks."""
        print(f"\nBuilding vector index with {len(documents)} chunks...")

        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name="banking_docs",
        )

        print(f"Index built and persisted to {self.persist_dir}")

    def load_index(self):
        """Load existing vector store from disk."""
        self.vectorstore = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
            collection_name="banking_docs",
        )
        print(f"Index loaded from {self.persist_dir}")

    def search(self, query: str, top_k: Optional[int] = None) -> list[dict]:
        """
        Search for relevant document chunks.
        Returns chunks with relevance scores and metadata.
        """
        if self.vectorstore is None:
            raise RuntimeError("No index loaded. Call build_index() or load_index() first.")

        k = top_k or self.top_k

        results = self.vectorstore.similarity_search_with_relevance_scores(
            query=query,
            k=k,
        )

        retrieved = []
        for doc, score in results:
            retrieved.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", "unknown"),
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                "relevance": round(score, 4),
            })

        return retrieved


if __name__ == "__main__":
    from ingest import BankingDocumentIngester

    project_root = Path(__file__).parent.parent

    # Ingest
    ingester = BankingDocumentIngester()
    chunks = ingester.ingest(str(project_root / "data" / "sample_docs"))

    # Build index
    retriever = BankingRetriever(persist_dir=str(project_root / "chroma_db"))
    retriever.build_index(chunks)

    # Test search
    query = "Vadesiz hesap açmak için ne gerekiyor?"
    results = retriever.search(query, top_k=3)

    print(f"\nQuery: {query}")
    for i, r in enumerate(results):
        print(f"\n  Result {i+1} (relevance: {r['relevance']:.2f}):")
        print(f"  Source: {r['source']}")
        print(f"  Content: {r['content'][:200]}...")
