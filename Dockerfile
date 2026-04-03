FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build vector index from sample docs
RUN cd src && python -c "from ingest import BankingDocumentIngester; from retriever import BankingRetriever; i=BankingDocumentIngester(); chunks=i.ingest('../data/sample_docs'); r=BankingRetriever(persist_dir='../chroma_db'); r.build_index(chunks)"

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
