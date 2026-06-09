"""
RAG API — single backend with pluggable strategies.

Run:
    uvicorn app:app --reload --port 8000
"""

from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from pathlib import Path
import os
import time

from strategies import get_strategy, list_strategies
from config import QDRANT_HOST, QDRANT_PORT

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


def _resolve_strategy(strategy: str):
    try:
        return get_strategy(strategy)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/")
def home():
    return {
        "message": "RAG API Running",
        "strategies": list_strategies(),
        "qdrant": {"host": QDRANT_HOST, "port": QDRANT_PORT},
    }


@app.get("/strategies")
def strategies():
    return list_strategies()


@app.post("/upload")
async def upload(strategy: str, file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    impl = _resolve_strategy(strategy)
    from config import upload_dir
    save_dir = upload_dir(strategy)
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        path = os.path.join(str(save_dir), file.filename)
        with open(path, "wb") as f:
            f.write(await file.read())

        result = impl.upload(path, file.filename)
        result["strategy"] = strategy
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.post("/chat")
async def chat(strategy: str, question: str):
    impl = _resolve_strategy(strategy)
    start = time.perf_counter()
    result = impl.chat(question)
    result["execution_ms"] = round((time.perf_counter() - start) * 1000, 2)
    result["strategy"] = strategy
    return result
