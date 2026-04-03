"""
Document Ingestion Pipeline
Loads banking documents, splits into chunks, and stores in vector database.
Supports: TXT, PDF, DOCX
"""

import os
from pathlib import Path
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain_core.documents import Document


class BankingDocumentIngester:
    """
    Ingests banking documents into chunks optimized for retrieval.
    Uses overlapping chunks to preserve context across boundaries.
    """

    LOADER_MAP = {
        ".txt": TextLoader,
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
    }

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def load_document(self, file_path: str) -> list[Document]:
        """Load a single document based on its extension."""
        ext = Path(file_path).suffix.lower()
        loader_class = self.LOADER_MAP.get(ext)

        if loader_class is None:
            print(f"  Skipping unsupported file: {file_path}")
            return []

        try:
            loader = loader_class(file_path)
            docs = loader.load()

            # Add metadata
            for doc in docs:
                doc.metadata["source_file"] = Path(file_path).name
                doc.metadata["file_type"] = ext

            return docs
        except Exception as e:
            print(f"  Error loading {file_path}: {e}")
            return []

    def load_directory(self, dir_path: str) -> list[Document]:
        """Load all supported documents from a directory."""
        docs = []
        dir_path = Path(dir_path)

        for file_path in sorted(dir_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in self.LOADER_MAP:
                print(f"  Loading: {file_path.name}")
                docs.extend(self.load_document(str(file_path)))

        print(f"  Loaded {len(docs)} document(s)")
        return docs

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Split documents into retrieval-optimized chunks."""
        chunks = self.text_splitter.split_documents(documents)

        # Add chunk index to metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source_file', 'unknown')}_{i}"

        print(f"  Created {len(chunks)} chunks")
        return chunks

    def ingest(self, docs_dir: str) -> list[Document]:
        """Full ingestion pipeline: load -> chunk -> return."""
        print(f"\nIngesting documents from: {docs_dir}")
        documents = self.load_directory(docs_dir)
        chunks = self.chunk_documents(documents)
        return chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-dir", default="data/sample_docs")
    args = parser.parse_args()

    ingester = BankingDocumentIngester()
    chunks = ingester.ingest(args.docs_dir)

    print(f"\nSample chunk:")
    if chunks:
        print(f"  Content: {chunks[0].page_content[:200]}...")
        print(f"  Metadata: {chunks[0].metadata}")
