"""Shared helpers used by multiple strategies."""

import os
from fastapi import HTTPException
from openai import OpenAI
from pypdf import PdfReader

from config import LLM_BASE_URL, LLM_MODEL

_openai_client = None


def get_llm_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY is not set. Add it to backend/.env and restart the server.",
            )
        _openai_client = OpenAI(api_key=api_key, base_url=LLM_BASE_URL)
    return _openai_client


def extract_pages(path: str) -> list[dict]:
    reader = PdfReader(path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page_number": page_number, "text": text})
    return pages


def extract_pdf_text(path: str) -> str:
    return "\n".join(page["text"] for page in extract_pages(path)).strip()


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - chunk_overlap
    return chunks


def generate_answer(question: str, context: str, *, cite: bool = False) -> str:
    system = "Answer only using the provided context. If unsure, say you don't know."
    if cite:
        system += " Cite sources inline using [1], [2], etc."

    response = get_llm_client().chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content
