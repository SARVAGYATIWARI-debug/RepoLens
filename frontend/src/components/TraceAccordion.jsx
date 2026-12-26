import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronRight, Loader2 } from "lucide-react";

export default function TraceAccordion({ steps = [], isStreaming = false, durationMs = null }) {
  const [expanded, setExpanded] = useState(isStreaming);
  const [userToggled, setUserToggled] = useState(false);

  // Auto-open while streaming, auto-collapse once streaming finishes (unless manually toggled)
  useEffect(() => {
    if (userToggled) return;
    setExpanded(isStreaming);
  }, [isStreaming, userToggled]);

  if (!steps || steps.length === 0) return null;

  const toolCalls = steps.filter((s) => String(s.step || "").startsWith("tool:") && !String(s.step).endsWith(":done"));
  const toolCount = toolCalls.length;
  const secondsLabel = durationMs ? `${(durationMs / 1000).toFixed(1)}s` : "0.1s";

  const summaryLabel = isStreaming
    ? `Thinking · ${toolCount} tool${toolCount === 1 ? "" : "s"} called`
    : `Thought for ${secondsLabel} · ${toolCount} tool${toolCount === 1 ? "" : "s"} used`;

  return (
    <div className="mb-2 rounded-md border border-white/[0.07] bg-[#0A0A0B]/70">
      <button
        type="button"
        onClick={() => {
          setUserToggled(true);
          setExpanded((prev) => !prev);
        }}
        className="flex w-full items-center justify-between px-2.5 py-1.5 text-left text-[11px] text-[#A1A1AA] transition-colors hover:text-[#F4F4F5]"
      >
        <span className="flex items-center gap-1.5 font-mono">
          {isStreaming ? (
            <Loader2 className="h-3 w-3 animate-spin text-[#F4F4F5]" />
          ) : (
            <ChevronRight
              className={`h-3 w-3 transition-transform duration-150 ${expanded ? "rotate-90" : ""}`}
            />
          )}
          <span>{summaryLabel}</span>
        </span>
        <span className="font-mono text-[10px] text-[#71717A]">{steps.length} steps</span>
      </button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden border-t border-white/[0.06]"
          >
            <div className="max-h-40 space-y-1 overflow-y-auto px-2.5 py-2 font-mono text-[10.5px]">
              {steps.map((item, idx) => (
                <div key={`${item.step}-${idx}`} className="flex items-start justify-between gap-3 text-[#71717A]">
                  <span className="shrink-0 text-[#A1A1AA]">{item.step}</span>
                  <span className="truncate text-right">{item.detail}</span>
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
