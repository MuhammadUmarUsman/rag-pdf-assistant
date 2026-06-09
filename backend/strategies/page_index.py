"""Page-index RAG — one vector per PDF page."""

import uuid

from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from config import collection_name, get_qdrant_client, upload_dir
from strategies.shared import extract_pages, generate_answer

ID = "page_index"
LABEL = "Page Index"
DESCRIPTION = "Indexes each PDF page as one unit — retrieval by page"

COLLECTION = collection_name(ID)
TOP_K = 3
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


def upload(path: str, filename: str) -> dict:
    pages = extract_pages(path)
    if not pages:
        raise ValueError("No text found in PDF.")

    document_id = str(uuid.uuid4())
    vectors = _embed_texts([p["text"] for p in pages])
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "text": page["text"],
                "source": filename,
                "page_number": page["page_number"],
                "document_id": document_id,
            },
        )
        for page, vector in zip(pages, vectors)
    ]
    _ensure_collection()
    qdrant.upsert(collection_name=COLLECTION, points=points)
    return {
        "message": "PDF uploaded and indexed by page successfully",
        "document_id": document_id,
        "pages_indexed": len(pages),
    }


def chat(question: str) -> dict:
    _ensure_collection()
    query = embedding_model.encode(question, convert_to_numpy=True).tolist()
    hits = qdrant.query_points(collection_name=COLLECTION, query=query, limit=TOP_K).points
    if not hits:
        return {"answer": "No documents indexed yet. Upload a PDF first.", "sources": []}

    sections = []
    for hit in hits:
        page = hit.payload.get("page_number")
        sections.append(f"[Page {page}]\n{hit.payload['text']}")

    return {
        "answer": generate_answer(question, "\n\n".join(sections)),
        "sources": [
            {
                "text": h.payload["text"],
                "source": h.payload.get("source"),
                "page_number": h.payload.get("page_number"),
                "score": round(h.score, 4) if h.score is not None else None,
            }
            for h in hits
        ],
    }
