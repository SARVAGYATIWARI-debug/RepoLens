import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertCircle, ArrowUp, Check, Copy, CornerDownLeft, Square, Trash2 } from "lucide-react";
import { streamChat } from "../api/client";
import { isCitationOnlyCode, renderTextWithCitations, transformMarkdownChildren } from "./CitationPill";
import MermaidBlock from "./MermaidBlock";
import TraceAccordion from "./TraceAccordion";

const SAMPLE_PROMPTS = [
  "Where is authentication or request validation implemented?",
  "Trace the main entry point and API routing flow.",
  "Which files are most critical if I modify core config?",
];

function handleNeutralSheenMove(e) {
  const rect = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mouse-x", `${e.clientX - rect.left}px`);
  e.currentTarget.style.setProperty("--mouse-y", `${e.clientY - rect.top}px`);
}

function getStorageKey(repo) {
  if (!repo) return null;
  return `repolens:chat:${repo.repo_key}@${repo.commit_sha}`;
}

function loadChatState(repo) {
  const key = getStorageKey(repo);
  if (!key) return { threadId: null, messages: [] };
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return { threadId: null, messages: [] };
    const parsed = JSON.parse(raw);
    return {
      threadId: parsed.threadId || null,
      messages: Array.isArray(parsed.messages) ? parsed.messages : [],
    };
  } catch {
    return { threadId: null, messages: [] };
  }
}

function saveChatState(repo, threadId, messages) {
  const key = getStorageKey(repo);
  if (!key) return;
  try {
    localStorage.setItem(key, JSON.stringify({ threadId, messages }));
  } catch {
    // Ignore storage quota errors
  }
}

function MarkdownMessage({ content, onCitationClick }) {
  const components = useMemo(
    () => ({
      p: ({ children }) => (
        <p className="mb-2.5 leading-relaxed last:mb-0">
          {transformMarkdownChildren(children, onCitationClick)}
        </p>
      ),
      li: ({ children }) => (
        <li className="leading-relaxed">
          {transformMarkdownChildren(children, onCitationClick)}
        </li>
      ),
      blockquote: ({ children }) => (
        <blockquote className="my-2 border-l-2 border-white/20 pl-3 text-[#A1A1AA]">
          {transformMarkdownChildren(children, onCitationClick)}
        </blockquote>
      ),
      h1: ({ children }) => (
        <h1 className="mb-2 mt-3 text-sm font-semibold text-[#F4F4F5] first:mt-0">
          {transformMarkdownChildren(children, onCitationClick)}
        </h1>
      ),
      h2: ({ children }) => (
        <h2 className="mb-1.5 mt-3 text-[13px] font-semibold text-[#F4F4F5] first:mt-0">
          {transformMarkdownChildren(children, onCitationClick)}
        </h2>
      ),
      h3: ({ children }) => (
        <h3 className="mb-1 mt-2 text-xs font-semibold text-[#F4F4F5] first:mt-0">
          {transformMarkdownChildren(children, onCitationClick)}
        </h3>
      ),
      strong: ({ children }) => (
        <strong className="font-semibold text-[#F4F4F5]">
          {transformMarkdownChildren(children, onCitationClick)}
        </strong>
      ),
      em: ({ children }) => (
        <em className="italic">
          {transformMarkdownChildren(children, onCitationClick)}
        </em>
      ),
      ul: ({ children, ...props }) => (
        <ul className="mb-2.5 list-disc space-y-1 pl-5" {...props}>
          {children}
        </ul>
      ),
      ol: ({ start, children, ...props }) => (
        <ol start={start} className="mb-2.5 list-decimal space-y-1 pl-5" {...props}>
          {children}
        </ol>
      ),
      td: ({ children }) => (
        <td className="border border-white/[0.08] px-2 py-1 text-[11px]">
          {transformMarkdownChildren(children, onCitationClick)}
        </td>
      ),
      th: ({ children }) => (
        <th className="border border-white/[0.08] bg-[#151517] px-2 py-1 text-left text-[11px] font-medium text-[#F4F4F5]">
          {transformMarkdownChildren(children, onCitationClick)}
        </th>
      ),
      table: ({ children }) => (
        <div className="my-2 overflow-x-auto">
          <table className="w-full border-collapse text-xs">{children}</table>
        </div>
      ),
      code: ({ className, children, node, ...props }) => {
        const match = /language-(\w+)/.exec(className || "");
        const lang = match?.[1]?.toLowerCase() || "";
        const rawCode = String(children || "").replace(/\n$/, "");
        const isBlock = Boolean(className) || rawCode.includes("\n");

        if (isBlock && lang === "mermaid") {
          return <MermaidBlock code={rawCode} />;
        }

        if (isBlock) {
          return (
            <pre className="my-2 overflow-x-auto rounded-md border border-white/[0.07] bg-[#0A0A0B] p-2.5 font-mono text-[11px] leading-relaxed text-[#E4E4E7]">
              <code className={className} {...props}>
                {rawCode}
              </code>
            </pre>
          );
        }

        if (isCitationOnlyCode(rawCode)) {
          return <>{renderTextWithCitations(rawCode, onCitationClick, "code-cit")}</>;
        }

        return (
          <code
            className="rounded border border-white/[0.07] bg-[#151517] px-1 py-0.5 font-mono text-[11px] text-[#F4F4F5]"
            {...props}
          >
            {children}
          </code>
        );
      },
    }),
    [onCitationClick]
  );

  return (
    <div className="text-xs text-[#E4E4E7]">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {content || ""}
      </ReactMarkdown>
    </div>
  );
}

export default function ChatPanel({
  activeRepo = null,
  onCitationClick,
  pendingPrompt = null,
  onPendingPromptConsumed,
}) {
  const [messages, setMessages] = useState([]);
  const [threadId, setThreadId] = useState(null);
  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [copiedId, setCopiedId] = useState(null);

  const abortRef = useRef(null);
  const scrollRef = useRef(null);

  // Load persisted chat history when activeRepo changes
  useEffect(() => {
    abortRef.current?.abort();
    setIsStreaming(false);
    const loaded = loadChatState(activeRepo);
    setMessages(loaded.messages);
    setThreadId(loaded.threadId);
  }, [activeRepo]);

  // Persist non-streaming messages cleanly
  useEffect(() => {
    if (!activeRepo || isStreaming) return;
    saveChatState(activeRepo, threadId, messages);
  }, [activeRepo, threadId, messages, isStreaming]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  const sendMessage = useCallback(
    async (rawQuery) => {
      const query = (rawQuery ?? draft).trim();
      if (!activeRepo || !query || isStreaming) return;

      setDraft("");
      const userMsgId = `u-${Date.now()}`;
      const assistantMsgId = `a-${Date.now() + 1}`;
      const startedAt = performance.now();

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: "user", content: query },
        {
          id: assistantMsgId,
          role: "assistant",
          content: "",
          traceSteps: [],
          citations: [],
          cached: false,
          durationMs: null,
          error: null,
          isStreaming: true,
        },
      ]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      let resolvedThreadId = threadId;

      try {
        await streamChat(
          {
            repoKey: activeRepo.repo_key,
            commitSha: activeRepo.commit_sha,
            query,
            threadId,
          },
          {
            signal: controller.signal,
            onEvent: (eventName, data) => {
              if (eventName === "trace") {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? { ...m, traceSteps: [...(m.traceSteps || []), data] }
                      : m
                  )
                );
              } else if (eventName === "token") {
                const tokenText = String(data?.content || "");
                if (!tokenText) return;
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId ? { ...m, content: (m.content || "") + tokenText } : m
                  )
                );
              } else if (eventName === "citations") {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          content: data?.cleaned_answer ? data.cleaned_answer : m.content,
                          citations: Array.isArray(data?.citations) ? data.citations : [],
                        }
                      : m
                  )
                );
              } else if (eventName === "done") {
                if (data?.thread_id) {
                  resolvedThreadId = data.thread_id;
                  setThreadId(data.thread_id);
                }
                const elapsed = Math.max(50, Math.round(performance.now() - startedAt));
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          cached: Boolean(data?.cached),
                          durationMs: elapsed,
                          isStreaming: false,
                        }
                      : m
                  )
                );
              } else if (eventName === "error") {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? { ...m, error: data?.message || "Chat error", isStreaming: false }
                      : m
                  )
                );
              }
            },
          }
        );
      } catch (err) {
        if (err.name === "AbortError") {
          const elapsed = Math.max(50, Math.round(performance.now() - startedAt));
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? {
                    ...m,
                    content: m.content || "_Generation stopped._",
                    durationMs: elapsed,
                    isStreaming: false,
                  }
                : m
            )
          );
        } else {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, error: err.message || "Failed to reach backend chat stream.", isStreaming: false }
                : m
            )
          );
        }
      } finally {
        setIsStreaming(false);
        if (resolvedThreadId) {
          setThreadId(resolvedThreadId);
        }
      }
    },
    [activeRepo, draft, isStreaming, threadId]
  );

  useEffect(() => {
    if (pendingPrompt && activeRepo && !isStreaming) {
      sendMessage(pendingPrompt);
      onPendingPromptConsumed?.();
    }
  }, [pendingPrompt, activeRepo, isStreaming, sendMessage, onPendingPromptConsumed]);

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleClear = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setMessages([]);
    setThreadId(null);
    if (activeRepo) saveChatState(activeRepo, null, []);
  };

  const handleCopyAnswer = async (msg) => {
    try {
      await navigator.clipboard.writeText(msg.content || "");
      setCopiedId(msg.id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="flex h-full flex-col bg-[#0F0F11]">
      {/* Quiet Left-Aligned Header */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-white/[0.07] px-3">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA]">
            Assistant
          </span>
          <span className="font-mono text-[11px] text-[#71717A]">gemini-3.5-flash-lite</span>
        </div>

        <div className="flex items-center gap-1.5">
          {messages.length > 0 && (
            <button
              type="button"
              onClick={handleClear}
              title="Clear chat history"
              className="inline-flex h-6 items-center gap-1 rounded border border-white/[0.07] px-1.5 text-[11px] text-[#71717A] transition-colors hover:border-white/20 hover:text-[#F4F4F5]"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          )}
          <motion.button
            type="button"
            whileTap={{ scale: 0.97 }}
            disabled={!activeRepo || isStreaming}
            onClick={() => sendMessage("Generate the architecture diagram of this repository.")}
            className="h-6 rounded border border-white/[0.07] bg-transparent px-2 text-[11px] text-[#A1A1AA] transition-colors duration-150 hover:border-white/20 hover:bg-[#151517] hover:text-[#F4F4F5] disabled:cursor-not-allowed disabled:opacity-40"
          >
            Architecture
          </motion.button>
          <motion.button
            type="button"
            whileTap={{ scale: 0.97 }}
            disabled={!activeRepo || isStreaming}
            onClick={() => sendMessage("Generate an onboarding guide for this repository.")}
            className="h-6 rounded border border-white/[0.07] bg-transparent px-2 text-[11px] text-[#A1A1AA] transition-colors duration-150 hover:border-white/20 hover:bg-[#151517] hover:text-[#F4F4F5] disabled:cursor-not-allowed disabled:opacity-40"
          >
            Onboarding
          </motion.button>
        </div>
      </div>

      {/* Thread / Empty Starter List */}
      <div
        ref={scrollRef}
        className={`flex flex-1 flex-col overflow-y-auto p-3.5 ${
          messages.length === 0 ? "justify-end" : "space-y-4"
        }`}
      >
        {messages.length === 0 ? (
          <div className="space-y-3">
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ type: "spring", stiffness: 420, damping: 32 }}
            >
              <p className="text-xs font-medium text-[#F4F4F5]">
                {activeRepo ? `Ask about ${activeRepo.repo_key}` : "Ask about the codebase"}
              </p>
              <p className="mt-0.5 text-[11.5px] text-[#71717A]">
                Answers are grounded in indexed AST chunks with clickable line citations.
              </p>
            </motion.div>

            <div className="space-y-1.5">
              {SAMPLE_PROMPTS.map((prompt, idx) => (
                <motion.button
                  key={prompt}
                  type="button"
                  disabled={!activeRepo}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ type: "spring", stiffness: 420, damping: 32, delay: 0.04 * (idx + 1) }}
                  whileTap={{ scale: 0.99 }}
                  onClick={() => sendMessage(prompt)}
                  className="group flex w-full items-center justify-between gap-2 rounded-md border border-white/[0.07] bg-[#151517]/70 px-2.5 py-2 text-left text-xs text-[#A1A1AA] transition-colors duration-150 hover:border-white/[0.15] hover:bg-[#151517] hover:text-[#F4F4F5] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <span className="truncate">{prompt}</span>
                  <kbd className="shrink-0 rounded border border-white/[0.08] border-b-2 border-b-zinc-700/80 bg-[#0F0F11] px-1 py-0.5 text-[#71717A] opacity-0 transition-opacity duration-150 group-hover:opacity-100">
                    <CornerDownLeft className="h-2.5 w-2.5" />
                  </kbd>
                </motion.button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) =>
            msg.role === "user" ? (
              <div
                key={msg.id}
                className="ml-auto max-w-[90%] rounded-md border border-white/[0.08] bg-[#151517] px-3 py-2 text-xs text-[#F4F4F5]"
              >
                {msg.content}
              </div>
            ) : (
              <div key={msg.id} className="space-y-1.5">
                <TraceAccordion
                  steps={msg.traceSteps}
                  isStreaming={msg.isStreaming}
                  durationMs={msg.durationMs}
                />

                {msg.error ? (
                  <div className="rounded-md border border-[#EF4444]/30 bg-[#EF4444]/10 p-2.5 text-xs text-red-200">
                    <div className="flex items-start gap-2">
                      <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#EF4444]" />
                      <span>{msg.error}</span>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-md border border-white/[0.06] bg-[#0A0A0B]/40 px-3 py-2.5">
                    {msg.content ? (
                      <MarkdownMessage content={msg.content} onCitationClick={onCitationClick} />
                    ) : (
                      msg.isStreaming && (
                        <span className="font-mono text-[11px] text-[#71717A]">Generating...</span>
                      )
                    )}

                    {!msg.isStreaming && msg.content && (
                      <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.06] pt-2">
                        <div className="flex items-center gap-2 font-mono text-[10px] text-[#71717A]">
                          {msg.cached && (
                            <span className="inline-flex items-center gap-1 rounded border border-white/[0.08] bg-[#151517] px-1.5 py-0.5 text-[#A1A1AA]">
                              <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" />
                              QA Cache
                            </span>
                          )}
                          {msg.citations?.length > 0 && (
                            <span>{msg.citations.length} verified citation{msg.citations.length === 1 ? "" : "s"}</span>
                          )}
                        </div>

                        <button
                          type="button"
                          onClick={() => handleCopyAnswer(msg)}
                          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] text-[#71717A] transition-colors hover:bg-white/[0.05] hover:text-[#F4F4F5]"
                        >
                          {copiedId === msg.id ? (
                            <>
                              <Check className="h-3 w-3 text-[#22C55E]" />
                              <span className="text-[#22C55E]">Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )
          )
        )}
      </div>

      {/* Bottom Composer with Cursor-Tracking Neutral Hairline Sheen */}
      <div className="border-t border-white/[0.07] p-2.5">
        <div
          onMouseMove={handleNeutralSheenMove}
          className="neutral-sheen-border flex items-end gap-2 rounded-md border border-white/[0.08] bg-[#151517] p-2 transition-colors duration-150 focus-within:border-white/25"
        >
          <textarea
            rows={2}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
              }
            }}
            placeholder={
              activeRepo
                ? `Ask about ${activeRepo.repo_key}... (Enter to send)`
                : "Open a repository to start asking questions..."
            }
            disabled={!activeRepo}
            className="max-h-28 flex-1 resize-none bg-transparent text-xs text-[#F4F4F5] placeholder-[#71717A] outline-none disabled:cursor-not-allowed disabled:opacity-50"
          />
          {isStreaming ? (
            <motion.button
              type="button"
              whileTap={{ scale: 0.97 }}
              onClick={handleStop}
              title="Stop generating"
              className="flex h-7 shrink-0 items-center gap-1 rounded border border-white/[0.15] bg-[#0F0F11] px-2 text-[11px] font-medium text-[#F4F4F5] transition-colors hover:bg-white/[0.08]"
            >
              <Square className="h-3 w-3 fill-current" />
              <span>Stop</span>
            </motion.button>
          ) : (
            <motion.button
              type="button"
              whileTap={{ scale: 0.97 }}
              disabled={!activeRepo || !draft.trim()}
              onClick={() => sendMessage()}
              title="Send message"
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded bg-[#F4F4F5] text-[#0A0A0B] shadow-[inset_0_1px_0_rgba(255,255,255,0.8)] transition-colors duration-150 hover:bg-white disabled:cursor-not-allowed disabled:bg-white/[0.07] disabled:text-[#71717A] disabled:shadow-none"
            >
              <ArrowUp className="h-3.5 w-3.5" />
            </motion.button>
          )}
        </div>
      </div>
    </div>
  );
}
