from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import os
import uuid

load_dotenv(Path(__file__).resolve().parent / ".env")

app = FastAPI(title="RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    return JSONResponse(status_code=500, content={"detail": str(exc)})

UPLOAD_DIR = "uploads"
COLLECTION = "documents"
TOP_K = 4
EMBED_BATCH_SIZE = 64

os.makedirs(UPLOAD_DIR, exist_ok=True)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
VECTOR_SIZE = (
    embedding_model.get_embedding_dimension()
    if hasattr(embedding_model, "get_embedding_dimension")
    else embedding_model.get_sentence_embedding_dimension()
)

qdrant = QdrantClient("localhost", port=6333)


def ensure_collection() -> None:
    if COLLECTION not in {c.name for c in qdrant.get_collections().collections}:
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


ensure_collection()

_openai_client = None


def get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY is not set. Add it to backend/.env and restart the server.",
            )
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    length_function=len,
)


def extract_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


@app.get("/")
def home():
    return {"message": "RAG API Running"}


@app.post("/upload")
async def upload(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as f:
            f.write(await file.read())

        text = extract_pdf_text(path)
        if not text:
            raise HTTPException(status_code=422, detail="No text found in PDF.")

        chunks = text_splitter.split_text(text)
        if not chunks:
            raise HTTPException(status_code=422, detail="Could not create text chunks.")

        vectors = embedding_model.encode(
            chunks,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        document_id = str(uuid.uuid4())
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={
                    "text": chunk,
                    "source": file.filename,
                    "chunk_index": i,
                    "document_id": document_id,
                },
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]

        ensure_collection()
        qdrant.upsert(collection_name=COLLECTION, points=points)

        return {
            "message": "PDF uploaded and processed successfully",
            "document_id": document_id,
            "chunks_indexed": len(chunks),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.post("/chat")
async def chat(question: str):
    ensure_collection()
    query_vector = embedding_model.encode(question, convert_to_numpy=True)

    results = qdrant.query_points(
        collection_name=COLLECTION,
        query=query_vector.tolist(),
        limit=TOP_K,
    )

    if not results.points:
        return {"answer": "No documents indexed yet. Upload a PDF first.", "sources": []}

    context = "\n\n".join(hit.payload["text"] for hit in results.points)

    response = get_openai_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Answer only using the provided context. If unsure, say you don't know.",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
        temperature=0,
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": [
            {
                "text": hit.payload["text"],
                "source": hit.payload.get("source"),
                "score": round(hit.score, 4) if hit.score is not None else None,
            }
            for hit in results.points
        ],
    }
