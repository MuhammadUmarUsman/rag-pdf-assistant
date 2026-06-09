"""Custom RAG — hand-rolled chunking, vector search, LLM."""

import uuid

from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from config import collection_name, get_qdrant_client, upload_dir
from strategies.shared import extract_pdf_text, generate_answer, split_text

ID = "custom"
LABEL = "Custom"
DESCRIPTION = "Hand-rolled pipeline with SentenceTransformers + Qdrant + LLM"

COLLECTION = collection_name(ID)
TOP_K = 4
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
EMBED_BATCH_SIZE = 64

_upload = upload_dir(ID)
_upload.mkdir(parents=True, exist_ok=True)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
VECTOR_SIZE = (
    embedding_model.get_embedding_dimension()
    if hasattr(embedding_model, "get_embedding_dimension")
    else embedding_model.get_sentence_embedding_dimension()
)
qdrant = get_qdrant_client()


def _ensure_collection() -> None:
    if COLLECTION not in {c.name for c in qdrant.get_collections().collections}:
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def _embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = embedding_model.encode(
        texts, batch_size=EMBED_BATCH_SIZE, show_progress_bar=False, convert_to_numpy=True
    )
    return [v.tolist() for v in vectors]


def _index(chunks: list[str], source: str) -> tuple[str, int]:
    document_id = str(uuid.uuid4())
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={"text": chunk, "source": source, "chunk_index": i, "document_id": document_id},
        )
        for i, (chunk, vector) in enumerate(zip(chunks, _embed_texts(chunks)))
    ]
    _ensure_collection()
    qdrant.upsert(collection_name=COLLECTION, points=points)
    return document_id, len(chunks)


def upload(path: str, filename: str) -> dict:
    text = extract_pdf_text(path)
    if not text:
        raise ValueError("No text found in PDF.")
    chunks = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("Could not create text chunks.")
    document_id, count = _index(chunks, filename)
    return {
        "message": "PDF uploaded and processed successfully",
        "document_id": document_id,
        "chunks_indexed": count,
    }


def chat(question: str) -> dict:
    _ensure_collection()
    query = embedding_model.encode(question, convert_to_numpy=True).tolist()
    hits = qdrant.query_points(collection_name=COLLECTION, query=query, limit=TOP_K).points
    if not hits:
        return {"answer": "No documents indexed yet. Upload a PDF first.", "sources": []}

    context = "\n\n".join(h.payload["text"] for h in hits)
    return {
        "answer": generate_answer(question, context),
        "sources": [
            {
                "text": h.payload["text"],
                "source": h.payload.get("source"),
                "score": round(h.score, 4) if h.score is not None else None,
            }
            for h in hits
        ],
    }
