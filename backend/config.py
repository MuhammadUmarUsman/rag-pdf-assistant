"""
Shared config for the RAG API.

Data layout (gitignored under backend/data/):

    backend/
      app.py
      config.py
      strategies/
      data/
        custom/uploads/       PDF files
        langchain/uploads/
        page_index/uploads/
        hybrid/uploads/
        hybrid/corpus.json    BM25 keyword index (hybrid only)

Vector collections live on your Qdrant Docker instance (default localhost:6333).
Each strategy uses its own collection: rag_custom, rag_langchain, etc.
"""

from pathlib import Path
import os

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"

LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

_qdrant_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _qdrant_client


def strategy_dir(strategy_id: str) -> Path:
    return DATA_DIR / strategy_id


def upload_dir(strategy_id: str) -> Path:
    return strategy_dir(strategy_id) / "uploads"


def corpus_path(strategy_id: str) -> Path:
    return strategy_dir(strategy_id) / "corpus.json"


def collection_name(strategy_id: str) -> str:
    return f"rag_{strategy_id}"


def ensure_collection(name: str, vector_size: int) -> None:
    client = get_qdrant_client()
    if name not in {c.name for c in client.get_collections().collections}:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
