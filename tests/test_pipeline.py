"""
Integration tests for the Banking FAQ Chatbot pipeline.
Tests ingestion, retrieval, guardrails, and end-to-end chat.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingest import BankingDocumentIngester
from retriever import BankingRetriever
from guardrails import BankingGuardrails
from chatbot import BankingChatbot

PROJECT_ROOT = Path(__file__).parent.parent
DOCS_DIR = str(PROJECT_ROOT / "data" / "sample_docs")
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db_test")


def test_ingestion():
    """Test document loading and chunking."""
    ingester = BankingDocumentIngester(chunk_size=500, chunk_overlap=100)
    chunks = ingester.ingest(DOCS_DIR)

    assert len(chunks) > 0, "No chunks created"
    assert all(hasattr(c, "page_content") for c in chunks), "Chunks missing page_content"
    assert all("source_file" in c.metadata for c in chunks), "Chunks missing source metadata"
    print(f"  PASS: Ingested {len(chunks)} chunks from sample docs")
    return chunks


def test_retriever(chunks):
    """Test vector store build and semantic search."""
    retriever = BankingRetriever(persist_dir=CHROMA_DIR)
    retriever.build_index(chunks)

    # Test Turkish banking query
    results = retriever.search("Vadesiz hesap nasil acilir?", top_k=3)

    assert len(results) > 0, "No search results"
    assert results[0]["source"] == "account_types.txt", f"Wrong source: {results[0]['source']}"
    assert results[0]["relevance"] > 0.3, f"Low relevance: {results[0]['relevance']}"
    print(f"  PASS: Retrieved {len(results)} results, top relevance={results[0]['relevance']:.2f}")
    return retriever


def test_guardrails():
    """Test out-of-scope detection and disclaimers."""
    guard = BankingGuardrails()

    # Should block investment advice
    result = guard.check_out_of_scope("Hangi hisseyi alayım?")
    assert result is not None, "Failed to block investment advice"

    # Should block personal info sharing
    result = guard.check_out_of_scope("TC kimlik numaram 12345678901")
    assert result is not None, "Failed to block PII"

    # Should allow banking questions
    result = guard.check_out_of_scope("EFT ücreti ne kadar?")
    assert result is None, "Incorrectly blocked valid question"

    # Test disclaimers
    answer = guard.add_disclaimers("Faiz oranı %25'tir.", "faiz oranı nedir?")
    assert "Not:" in answer, "Missing rate disclaimer"

    # Test PII sanitization
    sanitized = guard.sanitize_response("TC: 12345678901 kart: 1234 5678 9012 3456")
    assert "12345678901" not in sanitized, "TC number not masked"
    assert "1234 5678 9012 3456" not in sanitized, "Card number not masked"

    print("  PASS: All guardrail checks passed")


def test_chatbot_pipeline(retriever):
    """Test end-to-end chatbot pipeline (without LLM)."""
    chatbot = BankingChatbot(retriever=retriever)

    # Test valid question
    result = chatbot.chat("Kredi basvurusu icin ne gerekiyor?", session_id="test")
    assert "answer" in result
    assert "sources" in result
    assert "confidence" in result
    assert result["confidence"] > 0, "Zero confidence for valid query"

    # Test out-of-scope question
    result = chatbot.chat("Hangi hisseyi alayim?", session_id="test")
    assert result["filtered"] is True, "Investment advice not filtered"

    # Test session tracking
    assert "test" in chatbot.conversation_history
    assert len(chatbot.conversation_history["test"]) > 0

    print("  PASS: Chatbot pipeline working end-to-end")


def cleanup():
    """Remove test ChromaDB directory."""
    import shutil
    chroma_path = Path(CHROMA_DIR)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
        print("  Cleaned up test ChromaDB")


if __name__ == "__main__":
    print("\n=== Banking Chatbot Pipeline Tests ===\n")

    try:
        print("[1/4] Testing document ingestion...")
        chunks = test_ingestion()

        print("[2/4] Testing vector retrieval...")
        retriever = test_retriever(chunks)

        print("[3/4] Testing guardrails...")
        test_guardrails()

        print("[4/4] Testing chatbot pipeline...")
        test_chatbot_pipeline(retriever)

        print("\n=== ALL TESTS PASSED ===\n")
    finally:
        cleanup()
