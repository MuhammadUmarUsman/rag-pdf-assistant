/**
 * RAG strategy registry. IDs must match backend/strategies/*.py
 */
export const STRATEGIES = [
  {
    id: "custom",
    label: "Custom",
    description: "Hand-rolled pipeline with SentenceTransformers + Qdrant + LLM",
  },
  {
    id: "langchain",
    label: "LangChain",
    description: "LangChain embeddings, vector store, and retrieval chain",
  },
  {
    id: "page_index",
    label: "Page Index",
    description: "Indexes each PDF page as one unit — retrieval by page",
  },
  {
    id: "hybrid",
    label: "Hybrid",
    description: "Page->chunk indexing, BM25 + vector search, reranking, citations",
  },
];

export const COMPARE_MODE = "compare";

export function getStrategy(id) {
  return STRATEGIES.find((s) => s.id === id);
}

export function getActiveStrategies(selection) {
  if (selection === COMPARE_MODE) {
    return STRATEGIES;
  }
  const strategy = getStrategy(selection);
  return strategy ? [strategy] : [];
}

export const API_BASE = import.meta.env.DEV ? "/api" : "http://127.0.0.1:8000";
