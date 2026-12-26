import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  import.meta.env.VITE_API_URL ||
  "https://repolens-backend-en62.onrender.com";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    "Content-Type": "application/json",
  },
});

/**
 * Fetch backend, Redis, and Qdrant health status.
 * FastAPI returns 503 with structured JSON when Redis/Qdrant are degraded.
 */
export async function fetchHealth() {
  try {
    const res = await apiClient.get("/health");
    return { reachable: true, ...res.data };
  } catch (err) {
    if (err.response && err.response.data) {
      return { reachable: true, ...err.response.data };
    }
    return {
      reachable: false,
      status: "offline",
      service: "repolens-backend",
      redis: { ok: false, detail: "Backend unreachable" },
      qdrant: { ok: false, detail: "Backend unreachable" },
    };
  }
}

export async function fetchRepos() {
  const res = await apiClient.get("/repos");
  return res.data?.repos || [];
}

export async function fetchTree(repoKey, commitSha) {
  const res = await apiClient.get("/tree", {
    params: { repo_key: repoKey, commit_sha: commitSha },
  });
  return res.data;
}

export async function fetchFile(repoKey, commitSha, path) {
  const res = await apiClient.get("/file", {
    params: { repo_key: repoKey, commit_sha: commitSha, path },
  });
  return res.data;
}

function parseSseBlock(block) {
  const lines = block.split("\n");
  let eventName = "message";
  const dataLines = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (dataLines.length === 0) return null;
  const rawData = dataLines.join("\n");
  try {
    return { event: eventName, data: JSON.parse(rawData) };
  } catch {
    return { event: eventName, data: { raw: rawData } };
  }
}

/**
 * Stream Server-Sent Events from a POST endpoint using fetch + ReadableStream.
 * Buffers partial chunks cleanly so split network frames never break JSON parsing.
 */
export async function streamSSE(path, payload, { signal, onEvent } = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errJson = await response.json();
      if (errJson?.detail) detail = errJson.detail;
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(detail);
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const rawBlock = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        const parsed = parseSseBlock(rawBlock);
        if (parsed && onEvent) {
          onEvent(parsed.event, parsed.data);
        }
      }
    }

    const tail = (buffer + decoder.decode()).trim();
    if (tail) {
      const parsed = parseSseBlock(tail);
      if (parsed && onEvent) {
        onEvent(parsed.event, parsed.data);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export function streamIngest(repoUrl, { signal, onEvent } = {}) {
  return streamSSE("/ingest", { repo_url: repoUrl }, { signal, onEvent });
}

export function streamChat({ repoKey, commitSha, query, threadId }, { signal, onEvent } = {}) {
  return streamSSE(
    "/chat",
    {
      repo_key: repoKey,
      commit_sha: commitSha,
      query,
      thread_id: threadId || null,
    },
    { signal, onEvent }
  );
}
