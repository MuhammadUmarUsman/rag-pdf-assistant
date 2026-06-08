import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";

const INITIAL_MESSAGE = {
  id: 0,
  role: "bot",
  text: "Upload a PDF first, then ask anything about its contents.",
};

export default function App() {
  const [apiUrl, setApiUrl] = useState(
    import.meta.env.DEV ? "/api" : "http://127.0.0.1:8000"
  );
  const [apiOnline, setApiOnline] = useState(null);
  const [documentReady, setDocumentReady] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);
  const [messages, setMessages] = useState([INITIAL_MESSAGE]);
  const [question, setQuestion] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const nextId = useRef(1);

  const getBaseUrl = useCallback(
    () => apiUrl.replace(/\/$/, ""),
    [apiUrl]
  );

  const addMessage = useCallback((role, text, extra = {}) => {
    const id = nextId.current++;
    setMessages((prev) => [...prev, { id, role, text, ...extra }]);
    return id;
  }, []);

  const checkApi = useCallback(async () => {
    try {
      const res = await fetch(`${getBaseUrl()}/`);
      if (!res.ok) throw new Error("API unreachable");
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    }
  }, [getBaseUrl]);

  useEffect(() => {
    checkApi();
  }, [checkApi]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function uploadFile(file) {
    if (!file || file.type !== "application/pdf") {
      setUploadStatus({ text: "Please select a PDF file.", type: "error" });
      return;
    }

    setUploadStatus({ text: `Uploading "${file.name}"…`, type: "loading" });

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${getBaseUrl()}/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json().catch(() => ({}));

      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (${res.status})`);
      }

      setUploadStatus({
        text: data.message || "PDF uploaded and processed successfully",
        type: "success",
      });
      setDocumentReady(true);
      addMessage("bot", `Document "${file.name}" is ready. Ask me anything about it.`);
    } catch (err) {
      setUploadStatus({ text: err.message, type: "error" });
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
    if (!trimmed || !documentReady || isSending) return;

    setQuestion("");
    addMessage("user", trimmed);
    setIsSending(true);

    const typingId = addMessage("bot", "Thinking…", { typing: true });

    try {
      const url = `${getBaseUrl()}/chat?${new URLSearchParams({ question: trimmed })}`;
      const res = await fetch(url, { method: "POST" });
      const data = await res.json().catch(() => ({}));

      setMessages((prev) => prev.filter((m) => m.id !== typingId));

      if (!res.ok) {
        throw new Error(data.detail || `Chat failed (${res.status})`);
      }

      addMessage("bot", data.answer || "No answer returned.");
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== typingId));
      addMessage("error", err.message);
    } finally {
      setIsSending(false);
    }
  }

  const statusTitle =
    apiOnline === true
      ? "API online"
      : apiOnline === false
        ? "API offline — start the backend with uvicorn"
        : "Checking API…";

  return (
    <div className="app">
      <header>
        <h1>RAG Tester</h1>
        <p className="subtitle">Upload a PDF, then ask questions about its content.</p>
      </header>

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
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        <form className="chat-form" onSubmit={handleSubmit}>
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="What does the document say about…?"
            autoComplete="off"
            disabled={!documentReady || isSending}
          />
          <button type="submit" disabled={!documentReady || isSending}>
            Send
          </button>
        </form>
      </section>

      <footer>
        <label>
          API URL
          <input
            type="text"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            onBlur={checkApi}
          />
        </label>
        <span
          className={`status-dot ${
            apiOnline === true ? "online" : apiOnline === false ? "offline" : ""
          }`}
          title={statusTitle}
        />
      </footer>
    </div>
  );
}
