import React from "react";
import { FileCode2 } from "lucide-react";

const LINE_SPEC_SOURCE = String.raw`\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*`;
const CITATION_REGEX_SOURCE = String.raw`\[\[([^\[\]\n]+?):(${LINE_SPEC_SOURCE})\]\]`;
const SINGLE_CITATION_ONLY_RE = new RegExp(`^\\s*${CITATION_REGEX_SOURCE}\\s*$`);
const CITATION_LIST_ONLY_RE = new RegExp(
  String.raw`^\s*(?:\[\[[^\[\]\n]+?:${LINE_SPEC_SOURCE}\]\](?:\s*,\s*)?)+\s*$`
);

function parseLineSpec(rawLineSpec) {
  const normalized = rawLineSpec
    .split(",")
    .map((part) => part.replace(/\s+/g, ""))
    .filter(Boolean);
  const firstSegment = normalized[0] || "1";
  const [rawStart, rawEnd] = firstSegment.split("-");
  const startLine = Number.parseInt(rawStart, 10);
  const endLine = rawEnd ? Number.parseInt(rawEnd, 10) : startLine;
  return {
    startLine,
    endLine,
    lineLabel: normalized.join(", "),
  };
}

export default function CitationPill({ filePath, startLine, endLine, lineLabel, onClick }) {
  const shortName = filePath.includes("/") ? filePath.split("/").pop() : filePath;
  const displayLineLabel =
    lineLabel || (endLine && endLine !== startLine ? `${startLine}-${endLine}` : `${startLine}`);

  return (
    <button
      type="button"
      onClick={() => onClick?.({ filePath, startLine, endLine: endLine || startLine })}
      title={`${filePath}:${displayLineLabel}`}
      className="mx-0.5 inline-flex items-center gap-1 rounded border border-white/[0.1] bg-[#151517] px-1.5 py-0.5 align-baseline font-mono text-[11px] text-[#F4F4F5] transition-colors duration-150 hover:border-white/25 hover:bg-white/[0.08]"
    >
      <FileCode2 className="h-3 w-3 shrink-0 text-[#A1A1AA]" />
      <span>
        {shortName}:{displayLineLabel}
      </span>
    </button>
  );
}

/**
 * Returns true when an inline code snippet contains solely citation tag(s)
 * (e.g. `[[path:1-4]]`, `[[path:99, 131, 174]]`, or `[[a:1]], [[b:2]]`) so they render as clickable pills.
 */
export function isCitationOnlyCode(rawText) {
  if (typeof rawText !== "string") return false;
  return SINGLE_CITATION_ONLY_RE.test(rawText) || CITATION_LIST_ONLY_RE.test(rawText);
}

/**
 * Split plain string text into strings and <CitationPill /> elements.
 */
export function renderTextWithCitations(text, onCitationClick, keyPrefix = "cit") {
  if (typeof text !== "string" || !text.includes("[[")) {
    return text;
  }

  const regex = new RegExp(CITATION_REGEX_SOURCE, "g");
  const parts = [];
  let lastIndex = 0;
  let match;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const filePath = match[1].trim();
    const { startLine, endLine, lineLabel } = parseLineSpec(match[2]);

    parts.push(
      <CitationPill
        key={`${keyPrefix}-${match.index}`}
        filePath={filePath}
        startLine={startLine}
        endLine={endLine}
        lineLabel={lineLabel}
        onClick={onCitationClick}
      />
    );
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex === 0) return text;
  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

/**
 * Recursively transform React children inside Markdown non-code elements so
 * inline/fenced code blocks are never mangled.
 */
export function transformMarkdownChildren(children, onCitationClick) {
  return React.Children.map(children, (child, idx) => {
    if (typeof child === "string") {
      return renderTextWithCitations(child, onCitationClick, `c-${idx}`);
    }
    if (React.isValidElement(child) && child.type !== "code" && child.type !== "pre") {
      // Only recurse into native/plain wrapper elements without rewriting custom code renderers
      if (child.props && child.props.children && typeof child.type === "string") {
        return React.cloneElement(child, {
          ...child.props,
          children: transformMarkdownChildren(child.props.children, onCitationClick),
        });
      }
    }
    return child;
  });
}
