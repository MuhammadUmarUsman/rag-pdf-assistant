import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";
import {
  STRATEGIES,
  COMPARE_MODE,
  getActiveStrategies,
} from "./strategies";
import { askQuestion, checkApiHealth, uploadPdf } from "./apiClient";

const INITIAL_MESSAGE = {
  id: 0,
  role: "bot",
  text: "Choose a strategy, upload a PDF, then ask questions. Use Compare all to benchmark every approach side-by-side.",
};

function formatMetrics({ responseTimeMs, executionMs }) {
  const parts = [`Response time: ${responseTimeMs} ms`];
  if (executionMs != null) {
    parts.push(`Server execution: ${executionMs} ms`);
  }
  return parts.join(" · ");
}

export default function App() {
  const [strategySelection, setStrategySelection] = useState(STRATEGIES[0].id);
  const [apiOnline, setApiOnline] = useState(null);
  const [documentReady, setDocumentReady] = useState({});
  const [uploadStatus, setUploadStatus] = useState(null);
  const [messages, setMessages] = useState([INITIAL_MESSAGE]);
  const [question, setQuestion] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [lastBenchmark, setLastBenchmark] = useState(null);

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const nextId = useRef(1);

  const activeStrategies = getActiveStrategies(strategySelection);
  const isCompareMode = strategySelection === COMPARE_MODE;

  const isDocumentReady = useCallback(() => {
    if (isCompareMode) {
      return STRATEGIES.every((s) => documentReady[s.id]);
    }
    return Boolean(documentReady[strategySelection]);
  }, [strategySelection, documentReady, isCompareMode]);

  const addMessage = useCallback((role, text, extra = {}) => {
    const id = nextId.current++;
    setMessages((prev) => [...prev, { id, role, text, ...extra }]);
    return id;
  }, []);

  const checkApi = useCallback(async () => {
    try {
      await checkApiHealth();
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    }
  }, []);

  useEffect(() => {
    checkApi();
  }, [checkApi]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, lastBenchmark]);

  async function uploadFile(file) {
    if (!file || file.type !== "application/pdf") {
      setUploadStatus({ text: "Please select a PDF file.", type: "error" });
      return;
    }

    const targets = isCompareMode ? STRATEGIES : activeStrategies;
    setUploadStatus({
      text: `Uploading "${file.name}" with ${targets.map((s) => s.label).join(" & ")}…`,
      type: "loading",
    });

    const outcomes = await Promise.allSettled(
      targets.map(async (strategy) => {
        const data = await uploadPdf(strategy.id, file);
        return { strategy, data };
      })
    );

    const succeeded = outcomes.filter((o) => o.status === "fulfilled");
    const failed = outcomes.filter((o) => o.status === "rejected");

    if (succeeded.length > 0) {
      setDocumentReady((prev) => {
        const next = { ...prev };
        for (const { value } of succeeded) {
          next[value.strategy.id] = true;
        }
        return next;
      });
    }

    if (failed.length === 0) {
      setUploadStatus({
        text: `PDF uploaded with ${succeeded.length} strategy(s).`,
        type: "success",
      });
      addMessage(
        "bot",
        `Document "${file.name}" is ready for ${succeeded.map((s) => s.value.strategy.label).join(" and ")}.`
      );
    } else if (succeeded.length > 0) {
      setUploadStatus({
        text: `Partial upload: ${failed.map((f) => f.reason.message).join("; ")}`,
        type: "error",
      });
    } else {
      setUploadStatus({ text: failed[0].reason.message, type: "error" });
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) uploadFile(file);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || !isDocumentReady() || isSending || !apiOnline) return;

    setQuestion("");
    addMessage("user", trimmed);
    setIsSending(true);
    setLastBenchmark(null);

    const typingId = addMessage("bot", "Thinking…", { typing: true });
    const targets = isCompareMode ? STRATEGIES : activeStrategies;

    const outcomes = await Promise.allSettled(
      targets.map(async (strategy) => {
        const data = await askQuestion(strategy.id, trimmed);
        return { strategy, data };
      })
    );

    setMessages((prev) => prev.filter((m) => m.id !== typingId));

    const benchmarkRows = outcomes.map((outcome, index) => {
      const strategy = targets[index];
      if (outcome.status === "fulfilled") {
        return {
          strategyId: strategy.id,
          label: strategy.label,
          ok: true,
          answer: outcome.value.data.answer,
          citations: outcome.value.data.citations,
          responseTimeMs: outcome.value.data.responseTimeMs,
          executionMs: outcome.value.data.executionMs,
        };
      }
      return {
        strategyId: strategy.id,
        label: strategy.label,
        ok: false,
        error: outcome.reason.message,
      };
    });

    setLastBenchmark({ question: trimmed, rows: benchmarkRows });

    if (isCompareMode) {
      const allFailed = benchmarkRows.every((row) => !row.ok);
      if (allFailed) {
        addMessage("error", benchmarkRows[0].error);
      } else {
        addMessage("bot", "Comparison complete — see metrics below.");
      }
    } else {
      const row = benchmarkRows[0];
      if (row.ok) {
        addMessage("bot", row.answer, {
          metrics: {
            responseTimeMs: row.responseTimeMs,
            executionMs: row.executionMs,
          },
          citations: row.citations,
        });
      } else {
        addMessage("error", row.error);
      }
    }

    setIsSending(false);
  }

  return (
    <div className="app">
      <header>
        <h1>RAG Tester</h1>
        <p className="subtitle">
          One API, four strategies — custom, LangChain, page index, and hybrid.
        </p>
      </header>

      <section className="panel backend-panel">
        <h2>Strategy</h2>
        <div className="backend-options">
          {STRATEGIES.map((strategy) => (
            <label key={strategy.id} className="backend-option">
              <input
                type="radio"
                name="strategy"
                value={strategy.id}
                checked={strategySelection === strategy.id}
                onChange={() => setStrategySelection(strategy.id)}
              />
              <span className="backend-label">{strategy.label}</span>
            </label>
          ))}
          <label className="backend-option">
            <input
              type="radio"
              name="strategy"
              value={COMPARE_MODE}
              checked={isCompareMode}
              onChange={() => setStrategySelection(COMPARE_MODE)}
            />
            <span className="backend-label">Compare all</span>
          </label>
        </div>
        <p className="backend-hint">
          {isCompareMode
            ? "Uploads and questions run with every strategy in parallel."
            : getActiveStrategies(strategySelection)[0]?.description}
        </p>
        {apiOnline === false && (
          <p className="backend-warning">
            API offline — start the backend with: uvicorn app:app --reload --port 8000
          </p>
        )}
      </section>

      <section className="panel upload-panel">
        <h2>1. Upload document</h2>
        <div
          className={`dropzone${dragOver ? " dragover" : ""}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) uploadFile(file);
              e.target.value = "";
            }}
          />
          <p className="dropzone-text">
            Drop a PDF here or{" "}
            <button
              type="button"
              className="link-btn"
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
            >
              browse
            </button>
          </p>
          <p className="dropzone-hint">Only PDF files are supported</p>
        </div>

        {uploadStatus && (
          <div className={`upload-status ${uploadStatus.type}`}>
            {uploadStatus.text}
          </div>
        )}
      </section>

      <section className="panel chat-panel">
        <h2>2. Ask a question</h2>

        <div className="messages">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`message ${msg.role}${msg.typing ? " typing" : ""}`}
            >
              <p>{msg.text}</p>
              {msg.citations?.length > 0 && (
                <ul className="citations-list">
                  {msg.citations.map((cite) => (
                    <li key={cite.id}>
                      <strong>[{cite.id}]</strong> {cite.source}, p.{cite.page_number}
                      {cite.chunk_index != null && `, chunk ${cite.chunk_index}`}
                      <span className="citation-excerpt">
                        {cite.text.slice(0, 120)}
                        {cite.text.length > 120 ? "…" : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              {msg.metrics && (
                <p className="message-metrics">{formatMetrics(msg.metrics)}</p>
              )}
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {lastBenchmark?.rows?.length > 1 && (
          <div className="benchmark-panel">
            <h3>Benchmark: "{lastBenchmark.question}"</h3>
            <table className="benchmark-table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Response time</th>
                  <th>Server execution</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {lastBenchmark.rows.map((row) => (
                  <tr key={row.strategyId}>
                    <td>{row.label}</td>
                    <td>{row.ok ? `${row.responseTimeMs} ms` : "—"}</td>
                    <td>
                      {row.ok && row.executionMs != null
                        ? `${row.executionMs} ms`
                        : "—"}
                    </td>
                    <td className={row.ok ? "ok" : "fail"}>
                      {row.ok ? "OK" : row.error}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {lastBenchmark.rows.some((row) => row.ok) && (
              <div className="benchmark-answers">
                {lastBenchmark.rows
                  .filter((row) => row.ok)
                  .map((row) => (
                    <div key={row.strategyId} className="benchmark-answer">
                      <strong>{row.label}</strong>
                      <p>{row.answer}</p>
                      {row.citations?.length > 0 && (
                        <ul className="citations-list compact">
                          {row.citations.map((cite) => (
                            <li key={cite.id}>
                              [{cite.id}] {cite.source}, p.{cite.page_number}
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
              </div>
            )}
          </div>
        )}

        <form className="chat-form" onSubmit={handleSubmit}>
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="What does the document say about…?"
            autoComplete="off"
            disabled={!isDocumentReady() || isSending || !apiOnline}
          />
          <button
            type="submit"
            disabled={!isDocumentReady() || isSending || !apiOnline}
          >
            {isCompareMode ? "Compare" : "Send"}
          </button>
        </form>
      </section>

      <footer>
        <button type="button" className="link-btn" onClick={checkApi}>
          Refresh status
        </button>
        <span
          className={`status-dot ${
            apiOnline === true ? "online" : apiOnline === false ? "offline" : ""
          }`}
          title={
            apiOnline === true
              ? "API online"
              : apiOnline === false
                ? "API offline"
                : "Checking…"
          }
        />
      </footer>
    </div>
  );
}
