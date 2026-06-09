import { API_BASE } from "./strategies";

export async function checkApiHealth() {
  const res = await fetch(`${API_BASE}/`);
  if (!res.ok) throw new Error("API unreachable");
  return res.json();
}

export async function uploadPdf(strategy, file) {
  const formData = new FormData();
  formData.append("file", file);

  const url = `${API_BASE}/upload?${new URLSearchParams({ strategy })}`;
  const res = await fetch(url, { method: "POST", body: formData });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Upload failed (${res.status})`);
  }
  return data;
}

export async function askQuestion(strategy, question) {
  const start = performance.now();
  const url = `${API_BASE}/chat?${new URLSearchParams({ strategy, question })}`;
  const res = await fetch(url, { method: "POST" });
  const data = await res.json().catch(() => ({}));
  const responseTimeMs = Math.round(performance.now() - start);

  if (!res.ok) {
    throw new Error(data.detail || `Chat failed (${res.status})`);
  }

  return {
    ...data,
    responseTimeMs,
    executionMs: data.execution_ms ?? null,
  };
}
