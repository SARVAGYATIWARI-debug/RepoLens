import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, ArrowRight, Check, Loader2, Shield, X } from "lucide-react";
import { streamIngest } from "../api/client";

const PIPELINE_STEPS = [
  { id: "validating", label: "Validating URL & GitHub metadata" },
  { id: "cache_check", label: "Checking Redis repository cache" },
  { id: "cloning", label: "Shallow cloning repository" },
  { id: "filtering", label: "Filtering .gitignore, binaries & size limits" },
  { id: "redacting", label: "Scanning & redacting secrets" },
  { id: "parsing", label: "Parsing Tree-sitter AST & dependency graph" },
  { id: "embedding", label: "Generating dense + BM25 sparse embeddings" },
  { id: "indexing", label: "Upserting hybrid vectors to Qdrant" },
];

export default function IngestModal({
  open,
  onClose,
  initialUrl = "",
  autoStart = false,
  onIngestComplete,
}) {
  const [repoUrl, setRepoUrl] = useState(initialUrl);
  const [status, setStatus] = useState("idle"); // idle | running | done | error
  const [currentStage, setCurrentStage] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [completedStages, setCompletedStages] = useState(() => new Set());
  const [skippedStages, setSkippedStages] = useState(() => new Set());
  const [cacheHit, setCacheHit] = useState(false);
  const [redactedCount, setRedactedCount] = useState(null);
  const [resultMeta, setResultMeta] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const abortRef = useRef(null);
  const inputRef = useRef(null);
  const autoStartedRef = useRef(false);

  const resetProgress = () => {
    setStatus("idle");
    setCurrentStage("");
    setStatusMessage("");
    setCompletedStages(new Set());
    setSkippedStages(new Set());
    setCacheHit(false);
    setRedactedCount(null);
    setResultMeta(null);
    setErrorMsg("");
  };

  const startIngest = async (targetUrl) => {
    const cleaned = (targetUrl ?? repoUrl).trim();
    if (!cleaned) {
      setErrorMsg("Enter a valid public GitHub repository URL.");
      setStatus("error");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    resetProgress();
    setStatus("running");
    setCurrentStage("validating");

    try {
      await streamIngest(cleaned, {
        signal: controller.signal,
        onEvent: (eventName, data) => {
          if (eventName === "validating") {
            setCurrentStage("validating");
          } else if (eventName === "cache_hit") {
            setCompletedStages((prev) => new Set([...prev, "validating", "cache_check"]));
            setSkippedStages(new Set(["cloning", "filtering", "redacting", "parsing", "embedding", "indexing"]));
            setCacheHit(true);
            setRedactedCount(data.redacted_secrets_count ?? 0);
            setCurrentStage("done");
          } else if (eventName === "cache_miss") {
            setCompletedStages((prev) => new Set([...prev, "validating", "cache_check"]));
            setCurrentStage("cloning");
          } else if (["cloning", "filtering", "redacting", "parsing", "embedding", "indexing"].includes(eventName)) {
            const idx = PIPELINE_STEPS.findIndex((s) => s.id === eventName);
            setCompletedStages((prev) => {
              const next = new Set(prev);
              for (let i = 0; i < idx; i++) next.add(PIPELINE_STEPS[i].id);
              return next;
            });
            setCurrentStage(eventName);
            if (typeof data.message === "string" && data.message) {
              setStatusMessage(data.message);
            }
            if (eventName === "redacting" && typeof data.redacted_secrets_count === "number") {
              setRedactedCount(data.redacted_secrets_count);
            }
          } else if (eventName === "done") {
            setCompletedStages(new Set(PIPELINE_STEPS.map((s) => s.id)));
            setCurrentStage("done");
            setStatus("done");
            if (typeof data.redacted_secrets_count === "number") {
              setRedactedCount(data.redacted_secrets_count);
            }
            setResultMeta(data);
            onIngestComplete?.({
              repo_key: data.repo_key,
              commit_sha: data.commit_sha,
              total_files: Array.isArray(data.file_tree) ? data.file_tree.length : 0,
              total_chunks: data.total_chunks ?? 0,
              redacted_secrets_count: data.redacted_secrets_count ?? 0,
              ingested_at: new Date().toISOString(),
            });
          } else if (eventName === "error") {
            setErrorMsg(data.message || "Ingestion failed.");
            setStatus("error");
          }
        },
      });
    } catch (err) {
      if (err.name === "AbortError") {
        setStatus("idle");
        setCurrentStage("");
      } else {
        setErrorMsg(err.message || "Failed to connect to ingestion stream.");
        setStatus("error");
      }
    }
  };

  useEffect(() => {
    if (open) {
      setRepoUrl(initialUrl || "");
      resetProgress();
      autoStartedRef.current = false;
      if (autoStart && initialUrl) {
        autoStartedRef.current = true;
        startIngest(initialUrl);
      } else {
        const raf = requestAnimationFrame(() => inputRef.current?.focus());
        return () => cancelAnimationFrame(raf);
      }
    } else {
      abortRef.current?.abort();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, initialUrl, autoStart]);

  const handleClose = () => {
    abortRef.current?.abort();
    onClose();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/65 pt-[12vh] backdrop-blur-[2px]"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) handleClose();
          }}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: -6 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: -6 }}
            transition={{ type: "spring", stiffness: 460, damping: 34 }}
            className="w-full max-w-lg overflow-hidden rounded-lg border border-white/[0.08] bg-[#151517] shadow-[0_24px_60px_rgba(0,0,0,0.8)]"
          >
            {/* Header */}
            <div className="flex items-center justify-between border-b border-white/[0.07] px-4 py-3">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold text-[#F4F4F5]">Ingest GitHub Repository</span>
                {cacheHit && (
                  <span className="inline-flex items-center gap-1 rounded border border-white/[0.1] bg-[#0F0F11] px-1.5 py-0.5 font-mono text-[10px] text-[#F4F4F5]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" />
                    Cache Hit
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={handleClose}
                className="rounded p-1 text-[#71717A] transition-colors hover:bg-white/[0.06] hover:text-[#F4F4F5]"
                aria-label="Close modal"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Form */}
            <div className="space-y-4 p-4">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  startIngest();
                }}
                className="flex items-center gap-2"
              >
                <input
                  ref={inputRef}
                  type="url"
                  value={repoUrl}
                  onChange={(e) => setRepoUrl(e.target.value)}
                  disabled={status === "running"}
                  placeholder="https://github.com/owner/repository"
                  className="h-8 flex-1 rounded-md border border-white/[0.08] bg-[#0A0A0B] px-2.5 font-mono text-xs text-[#F4F4F5] placeholder-[#71717A] outline-none transition-colors focus:border-white/25 disabled:opacity-60"
                />
                {status === "running" ? (
                  <motion.button
                    type="button"
                    whileTap={{ scale: 0.97 }}
                    onClick={() => abortRef.current?.abort()}
                    className="h-8 shrink-0 rounded border border-white/[0.1] bg-[#0F0F11] px-3 text-xs font-medium text-[#A1A1AA] hover:text-[#F4F4F5]"
                  >
                    Cancel
                  </motion.button>
                ) : (
                  <motion.button
                    type="submit"
                    whileTap={{ scale: 0.97 }}
                    className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded bg-[#F4F4F5] px-3 text-xs font-medium text-[#0A0A0B] shadow-[inset_0_1px_0_rgba(255,255,255,0.8)] hover:bg-white"
                  >
                    <span>Ingest</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </motion.button>
                )}
              </form>

              {/* Live SSE Checklist */}
              {status !== "idle" && (
                <div className="space-y-1.5 rounded-md border border-white/[0.07] bg-[#0F0F11] p-3">
                  {status === "running" && statusMessage && (
                    <div className="mb-2 border-b border-white/[0.06] pb-2 font-mono text-[11px] text-[#A1A1AA]">
                      {statusMessage}
                    </div>
                  )}
                  {PIPELINE_STEPS.map((step) => {
                    const isDone = completedStages.has(step.id);
                    const isSkipped = skippedStages.has(step.id);
                    const isActive = status === "running" && currentStage === step.id;
                    return (
                      <div key={step.id} className="flex items-center justify-between text-xs">
                        <div className="flex items-center gap-2">
                          {isDone ? (
                            <Check className="h-3.5 w-3.5 text-[#22C55E]" />
                          ) : isActive ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-[#F4F4F5]" />
                          ) : (
                            <span className="h-3.5 w-3.5 flex items-center justify-center">
                              <span className="h-1.5 w-1.5 rounded-full bg-zinc-700" />
                            </span>
                          )}
                          <span
                            className={
                              isDone || isActive
                                ? "text-[#F4F4F5]"
                                : isSkipped
                                  ? "text-[#71717A] line-through"
                                  : "text-[#71717A]"
                            }
                          >
                            {step.label}
                          </span>
                        </div>
                        {isSkipped && <span className="font-mono text-[10px] text-[#71717A]">skipped</span>}
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Metrics Summary (Redacted Secrets + Chunks) */}
              {(redactedCount !== null || resultMeta) && status !== "error" && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-white/[0.07] bg-[#0F0F11] px-3 py-2 font-mono text-[11px] text-[#A1A1AA]">
                  <span className="inline-flex items-center gap-1.5">
                    <Shield className="h-3.5 w-3.5 text-[#22C55E]" />
                    <span>{redactedCount ?? 0} secrets redacted</span>
                  </span>
                  {resultMeta && (
                    <span>
                      {resultMeta.file_tree?.length ?? 0} files · {resultMeta.total_chunks ?? 0} chunks
                    </span>
                  )}
                </div>
              )}

              {/* Error State Card */}
              {status === "error" && errorMsg && (
                <div className="rounded-md border border-[#EF4444]/30 bg-[#EF4444]/10 p-3 text-xs text-red-200">
                  <div className="flex items-start gap-2">
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#EF4444]" />
                    <div className="min-w-0 flex-1">
                      <p className="font-medium text-red-300">Ingestion failed</p>
                      <p className="mt-0.5 max-h-40 overflow-y-auto whitespace-pre-wrap break-all text-[11px] text-red-200/80">
                        {errorMsg}
                      </p>
                    </div>
                  </div>
                </div>
              )}

              {status === "done" && (
                <div className="flex justify-end">
                  <motion.button
                    type="button"
                    whileTap={{ scale: 0.97 }}
                    onClick={handleClose}
                    className="h-7 rounded bg-[#F4F4F5] px-3 text-xs font-medium text-[#0A0A0B] shadow-[inset_0_1px_0_rgba(255,255,255,0.8)] hover:bg-white"
                  >
                    Open Workspace
                  </motion.button>
                </div>
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
