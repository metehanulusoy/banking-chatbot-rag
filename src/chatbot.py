"""
Banking Chatbot Orchestrator
Combines retrieval, generation, and guardrails into a complete chat pipeline.
"""

from typing import Optional
from pathlib import Path

from retriever import BankingRetriever
from guardrails import BankingGuardrails


class BankingChatbot:
    """
    RAG-based banking chatbot with guardrails.
    Retrieves context from bank documents and generates grounded answers.
    """

    SYSTEM_PROMPT = """Sen bir banka müşteri hizmetleri asistanısın. Görevin, müşterilerin bankacılık
ürünleri ve hizmetleri hakkındaki sorularını yanıtlamaktır.

KURALLAR:
1. SADECE sana verilen bağlam (context) bilgilerini kullanarak yanıt ver.
2. Bağlamda bulunmayan bilgileri ASLA uydurma.
3. Emin olmadığın durumlarda "Bu konuda kesin bilgi veremiyorum, lütfen müşteri hizmetlerini arayınız" de.
4. Yanıtlarını Türkçe ver.
5. Kısa, net ve anlaşılır yanıtlar ver.
6. Yatırım tavsiyesi verme.

BAĞLAM:
{context}

MÜŞTERİ SORUSU: {question}

YANIT:"""

    def __init__(
        self,
        retriever: BankingRetriever,
        llm_client=None,
        model_name: str = "gpt-4",
    ):
        self.retriever = retriever
        self.guardrails = BankingGuardrails()
        self.llm_client = llm_client
        self.model_name = model_name
        self.conversation_history: dict[str, list] = {}

    def _build_context(self, retrieved_docs: list[dict]) -> str:
        """Build context string from retrieved documents."""
        context_parts = []
        for doc in retrieved_docs:
            context_parts.append(
                f"[Kaynak: {doc['source']}]\n{doc['content']}"
            )
        return "\n\n---\n\n".join(context_parts)

    def _calculate_confidence(self, retrieved_docs: list[dict]) -> float:
        """Calculate answer confidence based on retrieval scores."""
        if not retrieved_docs:
            return 0.0

        # Weighted average of top results
        scores = [doc["relevance"] for doc in retrieved_docs[:3]]
        if not scores:
            return 0.0

        # Top result has most weight
        weights = [0.5, 0.3, 0.2][:len(scores)]
        confidence = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        return round(confidence, 4)

    def _generate_response(self, prompt: str) -> str:
        """Generate response using LLM."""
        if self.llm_client is None:
            # Fallback: return a template response when no LLM is configured
            return (
                "LLM bağlantısı yapılandırılmamış. Lütfen OPENAI_API_KEY "
                "ortam değişkenini ayarlayın veya yerel bir model kullanın."
            )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,  # Low temperature for factual responses
                max_tokens=500,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Yanıt oluşturulurken bir hata oluştu: {str(e)}"

    def chat(self, message: str, session_id: str = "default") -> dict:
        """
        Process a user message and return a response.
        Full pipeline: guardrails -> retrieve -> generate -> validate
        """
        # Step 1: Check guardrails (out-of-scope)
        redirect = self.guardrails.check_out_of_scope(message)
        if redirect:
            return {
                "answer": redirect,
                "sources": [],
                "confidence": 1.0,
                "session_id": session_id,
                "filtered": True,
            }

        # Step 2: Retrieve relevant documents
        retrieved = self.retriever.search(message, top_k=5)

        # Step 3: Check confidence
        confidence = self._calculate_confidence(retrieved)
        low_conf_msg = self.guardrails.check_confidence(confidence)
        if low_conf_msg:
            return {
                "answer": low_conf_msg,
                "sources": [],
                "confidence": confidence,
                "session_id": session_id,
                "filtered": True,
            }

        # Step 4: Build prompt and generate
        context = self._build_context(retrieved)
        prompt = self.SYSTEM_PROMPT.format(context=context, question=message)
        answer = self._generate_response(prompt)

        # Step 5: Post-processing
        answer = self.guardrails.add_disclaimers(answer, message)
        answer = self.guardrails.sanitize_response(answer)

        # Step 6: Format sources
        sources = [
            {
                "document": doc["source"],
                "chunk": doc["content"][:100] + "...",
                "relevance": doc["relevance"],
            }
            for doc in retrieved[:3]
        ]

        # Save to conversation history
        if session_id not in self.conversation_history:
            self.conversation_history[session_id] = []
        self.conversation_history[session_id].append(
            {"role": "user", "content": message}
        )
        self.conversation_history[session_id].append(
            {"role": "assistant", "content": answer}
        )

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "session_id": session_id,
            "filtered": False,
        }


if __name__ == "__main__":
    from ingest import BankingDocumentIngester

    project_root = Path(__file__).parent.parent

    # Build index
    ingester = BankingDocumentIngester()
    chunks = ingester.ingest(str(project_root / "data" / "sample_docs"))

    retriever = BankingRetriever(persist_dir=str(project_root / "chroma_db"))
    retriever.build_index(chunks)

    # Create chatbot (without LLM for demo)
    chatbot = BankingChatbot(retriever=retriever)

    # Test queries
    queries = [
        "Vadesiz hesap açmak için ne gerekiyor?",
        "EFT ücreti ne kadar?",
        "Hangi hisseyi alayım?",
        "Kredi başvurusu nasıl yapılır?",
    ]

    for q in queries:
        print(f"\n{'='*50}")
        print(f"Q: {q}")
        result = chatbot.chat(q)
        print(f"A: {result['answer'][:200]}")
        print(f"Confidence: {result['confidence']}")
        if result['sources']:
            print(f"Sources: {[s['document'] for s in result['sources']]}")
