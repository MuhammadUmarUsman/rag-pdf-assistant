"""Hybrid RAG — page→chunks, BM25 + vector, reranking, citations."""

import json
import uuid

from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import collection_name, corpus_path, get_qdrant_client, upload_dir
from strategies.shared import extract_pages, generate_answer, split_text

ID = "hybrid"
LABEL = "Hybrid"
DESCRIPTION = "Page->chunk indexing, BM25 + vector search, reranking, citations"

COLLECTION = collection_name(ID)
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EMBED_BATCH_SIZE = 64
HYBRID_POOL = 20
TOP_K = 4
RRF_K = 60

_upload = upload_dir(ID)
_corpus_path = corpus_path(ID)
_upload.mkdir(parents=True, exist_ok=True)
_corpus_path.parent.mkdir(parents=True, exist_ok=True)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
VECTOR_SIZE = (
    embedding_model.get_embedding_dimension()
    if hasattr(embedding_model, "get_embedding_dimension")
    else embedding_model.get_sentence_embedding_dimension()
)
qdrant = get_qdrant_client()

_corpus: list[dict] = []
_bm25: BM25Okapi | None = None


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _load_corpus() -> None:
    global _corpus, _bm25
    if _corpus_path.exists():
        _corpus = json.loads(_corpus_path.read_text(encoding="utf-8"))
    else:
        _corpus = []
    _bm25 = BM25Okapi([_tokenize(c["text"]) for c in _corpus]) if _corpus else None


def _save_corpus() -> None:
    _corpus_path.write_text(json.dumps(_corpus, ensure_ascii=False, indent=2), encoding="utf-8")


_load_corpus()


def _ensure_collection() -> None:
    if COLLECTION not in {c.name for c in qdrant.get_collections().collections}:
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def _pages_to_records(pages: list[dict], source: str, document_id: str) -> list[dict]:
    records = []
    for page in pages:
        for chunk_index, text in enumerate(split_text(page["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            records.append({
                "id": str(uuid.uuid4()),
                "text": text,
                "source": source,
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "document_id": document_id,
            })
    return records


def _embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = embedding_model.encode(
        texts, batch_size=EMBED_BATCH_SIZE, show_progress_bar=False, convert_to_numpy=True
    )
    return [v.tolist() for v in vectors]


def upload(path: str, filename: str) -> dict:
    global _corpus, _bm25
    pages = extract_pages(path)
    if not pages:
        raise ValueError("No text found in PDF.")

    document_id = str(uuid.uuid4())
    records = _pages_to_records(pages, filename, document_id)
    vectors = _embed_texts([r["text"] for r in records])
    points = [
        PointStruct(
            id=r["id"],
            vector=v,
            payload={
                "text": r["text"],
                "source": r["source"],
                "page_number": r["page_number"],
                "chunk_index": r["chunk_index"],
                "document_id": r["document_id"],
            },
        )
        for r, v in zip(records, vectors)
    ]
    _ensure_collection()
    qdrant.upsert(collection_name=COLLECTION, points=points)
    _corpus.extend(records)
    _save_corpus()
    _bm25 = BM25Okapi([_tokenize(c["text"]) for c in _corpus])

    return {
        "message": "PDF indexed with page-level chunks successfully",
        "document_id": document_id,
        "pages_indexed": len(pages),
        "chunks_indexed": len(records),
    }


def _search_vector(question: str) -> list[str]:
    query = embedding_model.encode(question, convert_to_numpy=True).tolist()
    hits = qdrant.query_points(collection_name=COLLECTION, query=query, limit=HYBRID_POOL).points
    return [h.id for h in hits]


def _search_bm25(question: str) -> list[str]:
    if not _bm25:
        return []
    scores = _bm25.get_scores(_tokenize(question))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [_corpus[i]["id"] for i, s in ranked[:HYBRID_POOL] if s > 0]


def _rrf(*ranked_lists: list[str]) -> list[str]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])]


def _get_chunk(chunk_id: str) -> dict | None:
    return next((c for c in _corpus if c["id"] == chunk_id), None)


def _rerank(question: str, chunk_ids: list[str]) -> list[dict]:
    chunks = [c for c in (_get_chunk(cid) for cid in chunk_ids) if c]
    if not chunks:
        return []
    scores = reranker.predict([(question, c["text"]) for c in chunks])
    return [c for c, _ in sorted(zip(chunks, scores), key=lambda x: -x[1])[:TOP_K]]


def chat(question: str) -> dict:
    _ensure_collection()
    if not _corpus:
        return {"answer": "No documents indexed yet. Upload a PDF first.", "sources": [], "citations": []}

    chunks = _rerank(question, _rrf(_search_vector(question), _search_bm25(question)))
    if not chunks:
        return {"answer": "No relevant context found.", "sources": [], "citations": []}

    context_parts, citations = [], []
    for i, chunk in enumerate(chunks, start=1):
        label = f'{chunk["source"]}, p.{chunk["page_number"]}, chunk {chunk["chunk_index"]}'
        context_parts.append(f"[{i}] ({label})\n{chunk['text']}")
        citations.append({
            "id": i,
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
        })

    return {
        "answer": generate_answer(question, "\n\n".join(context_parts), cite=True),
        "citations": citations,
        "sources": [
            {
                "text": c["text"],
                "source": c["source"],
                "page_number": c["page_number"],
                "chunk_index": c["chunk_index"],
            }
            for c in citations
        ],
    }
