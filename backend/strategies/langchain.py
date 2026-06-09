"""LangChain RAG — loaders, vector store, retrieval chain."""

import os
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from fastapi import HTTPException

from config import (
    LLM_BASE_URL,
    LLM_MODEL,
    collection_name,
    ensure_collection,
    get_qdrant_client,
    upload_dir,
)

ID = "langchain"
LABEL = "LangChain"
DESCRIPTION = "LangChain embeddings, vector store, and retrieval chain"

COLLECTION = collection_name(ID)
TOP_K = 4

_upload = upload_dir(ID)
_upload.mkdir(parents=True, exist_ok=True)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
VECTOR_SIZE = len(embeddings.embed_query("probe"))
qdrant_client = get_qdrant_client()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150, length_function=len)

_llm = None
_rag_chain = None
_vectorstore = None


def _collection_exists() -> bool:
    return COLLECTION in {c.name for c in qdrant_client.get_collections().collections}


def _reset_vectorstore() -> None:
    global _vectorstore, _rag_chain
    _vectorstore = None
    _rag_chain = None


def _get_vectorstore() -> QdrantVectorStore:
    global _vectorstore
    if not _collection_exists():
        _reset_vectorstore()
    ensure_collection(COLLECTION, VECTOR_SIZE)
    if _vectorstore is None:
        _vectorstore = QdrantVectorStore(
            client=qdrant_client, collection_name=COLLECTION, embedding=embeddings
        )
    return _vectorstore


def _get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set.")
        _llm = ChatOpenAI(model=LLM_MODEL, temperature=0, api_key=api_key, base_url=LLM_BASE_URL)
    return _llm


def _get_rag_chain():
    global _rag_chain
    if _rag_chain is None:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer only using the provided context. If unsure, say you don't know.\n\n{context}"),
            ("human", "{input}"),
        ])
        retriever = _get_vectorstore().as_retriever(search_kwargs={"k": TOP_K})
        document_chain = create_stuff_documents_chain(_get_llm(), prompt)
        _rag_chain = create_retrieval_chain(retriever, document_chain)
    return _rag_chain


def upload(path: str, filename: str) -> dict:
    pages = PyPDFLoader(path).load()
    for page in pages:
        page.metadata["source"] = filename
    chunks = text_splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No text found in PDF.")

    document_id = str(uuid.uuid4())
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["document_id"] = document_id

    ensure_collection(COLLECTION, VECTOR_SIZE)
    _get_vectorstore().add_documents(chunks)
    return {
        "message": "PDF uploaded and processed successfully",
        "document_id": document_id,
        "chunks_indexed": len(chunks),
    }


def chat(question: str) -> dict:
    ensure_collection(COLLECTION, VECTOR_SIZE)
    result = _get_rag_chain().invoke({"input": question})
    docs = result.get("context", [])
    if not docs:
        return {"answer": "No documents indexed yet. Upload a PDF first.", "sources": []}
    return {
        "answer": result["answer"],
        "sources": [
            {"text": d.page_content, "source": d.metadata.get("source"), "score": None}
            for d in docs
        ],
    }
