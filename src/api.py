"""
Banking Chatbot REST API
FastAPI endpoint for chat integration with banking channels.
"""

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="Banking FAQ Chatbot API",
    description="RAG-based chatbot for banking customer support",
    version="1.0.0",
)

# Initialize components
PROJECT_ROOT = Path(__file__).parent.parent
LOADED = False
chatbot = None

try:
    from retriever import BankingRetriever
    from chatbot import BankingChatbot

    retriever = BankingRetriever(persist_dir=str(PROJECT_ROOT / "chroma_db"))
    retriever.load_index()

    # Optional: connect OpenAI
    llm_client = None
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        from openai import OpenAI
        llm_client = OpenAI(api_key=api_key)

    chatbot = BankingChatbot(retriever=retriever, llm_client=llm_client)
    LOADED = True
except Exception as e:
    print(f"Warning: {e}")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = "default"

    class Config:
        json_schema_extra = {
            "example": {
                "message": "Vadesiz hesap açmak için ne gerekiyor?",
                "session_id": "user_123",
            }
        }


class SourceInfo(BaseModel):
    document: str
    chunk: str
    relevance: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    confidence: float
    session_id: str


@app.get("/health")
def health():
    return {"status": "healthy" if LOADED else "degraded", "index_loaded": LOADED}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Send a message to the banking chatbot."""
    if not LOADED:
        raise HTTPException(503, "Chatbot not initialized. Run ingest first.")

    result = chatbot.chat(request.message, request.session_id)

    return ChatResponse(
        answer=result["answer"],
        sources=[SourceInfo(**s) for s in result["sources"]],
        confidence=result["confidence"],
        session_id=result["session_id"],
    )


@app.post("/ingest")
def ingest_documents(docs_dir: str = "data/sample_docs"):
    """Re-ingest documents and rebuild the index."""
    try:
        from ingest import BankingDocumentIngester

        ingester = BankingDocumentIngester()
        chunks = ingester.ingest(str(PROJECT_ROOT / docs_dir))

        retriever.build_index(chunks)

        return {"status": "success", "chunks_indexed": len(chunks)}
    except Exception as e:
        raise HTTPException(500, f"Ingestion failed: {str(e)}")
