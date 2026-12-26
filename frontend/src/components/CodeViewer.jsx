import React, { useEffect, useRef, useState } from "react";
import Editor from "@monaco-editor/react";
import { motion } from "framer-motion";
import { AlertCircle, ArrowRight, ArrowUpRight, Check, Copy, FileCode } from "lucide-react";

const THEME_NAME = "repolens-carbon";

const SAMPLE_REPOS = [
  { slug: "fastapi/fastapi", url: "https://github.com/fastapi/fastapi" },
  { slug: "expressjs/express", url: "https://github.com/expressjs/express" },
  { slug: "pallets/flask", url: "https://github.com/pallets/flask" },
];

function handleNeutralSheenMove(e) {
  const rect = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mouse-x", `${e.clientX - rect.left}px`);
  e.currentTarget.style.setProperty("--mouse-y", `${e.clientY - rect.top}px`);
}

function defineCarbonTheme(monaco) {
  monaco.editor.defineTheme(THEME_NAME, {
    base: "vs-dark",
    inherit: true,
    rules: [
      { token: "comment", foreground: "71717A", fontStyle: "italic" },
      { token: "keyword", foreground: "F4F4F5", fontStyle: "bold" },
      { token: "string", foreground: "A1A1AA" },
      { token: "number", foreground: "D4D4D8" },
      { token: "type", foreground: "E4E4E7" },
    ],
    colors: {
      "editor.background": "#0A0A0B",
      "editor.foreground": "#E4E4E7",
      "editor.lineHighlightBackground": "#151517",
      "editor.lineHighlightBorder": "#FFFFFF00",
      "editorGutter.background": "#0A0A0B",
      "editorLineNumber.foreground": "#52525B",
      "editorLineNumber.activeForeground": "#F4F4F5",
      "editor.selectionBackground": "#FFFFFF1F",
      "editor.inactiveSelectionBackground": "#FFFFFF10",
      "editorCursor.foreground": "#F4F4F5",
      "editorIndentGuide.background1": "#18181B",
      "editorIndentGuide.activeBackground1": "#27272A",
      "scrollbarSlider.background": "#27272A80",
      "scrollbarSlider.hoverBackground": "#3F3F46AA",
    },
  });
}

export default function CodeViewer({
  file = null,
  loading = false,
  error = null,
  highlightedRange = null,
  hasActiveRepo = false,
  quickRepoUrl = "",
  onQuickRepoUrlChange,
  onQuickIngest,
}) {
  const editorRef = useRef(null);
  const monacoRef = useRef(null);
  const decorationIdsRef = useRef([]);
  const [copied, setCopied] = useState(false);
  const [inputFocused, setInputFocused] = useState(false);

  const applyHighlight = () => {
    const editor = editorRef.current;
    const monaco = monacoRef.current;
    if (!editor || !monaco || !file) return;

    if (!highlightedRange || highlightedRange.filePath !== file.path || !highlightedRange.startLine) {
      decorationIdsRef.current = editor.deltaDecorations(decorationIdsRef.current, []);
      return;
    }

    const maxLine = Math.max(1, file.total_lines || 1);
    const start = Math.max(1, Math.min(highlightedRange.startLine, maxLine));
    const end = Math.max(start, Math.min(highlightedRange.endLine || start, maxLine));

    decorationIdsRef.current = editor.deltaDecorations(decorationIdsRef.current, [
      {
        range: new monaco.Range(start, 1, end, 1),
        options: {
          isWholeLine: true,
          className: "repolens-citation-line",
          glyphMarginClassName: "repolens-citation-glyph",
        },
      },
    ]);

    editor.revealRangeInCenter(new monaco.Range(start, 1, end, 1), 0);
  };

  useEffect(() => {
    applyHighlight();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file?.path, file?.content, highlightedRange?.filePath, highlightedRange?.startLine, highlightedRange?.endLine]);

  const handleEditorMount = (editor, monaco) => {
    editorRef.current = editor;
    monacoRef.current = monaco;
    applyHighlight();
  };

  const handleCopy = async () => {
    if (!file?.content) return;
    try {
      await navigator.clipboard.writeText(file.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const breadcrumbs = file?.path ? file.path.split("/") : [];
  const hasActiveHighlight =
    file && highlightedRange && highlightedRange.filePath === file.path && highlightedRange.startLine;

  return (
    <div className="flex h-full flex-col bg-[#0A0A0B]">
      {/* Breadcrumb & File Meta Header */}
      <div className="flex h-9 shrink-0 items-center justify-between gap-3 border-b border-white/[0.07] bg-[#0F0F11] px-3">
        {file ? (
          <>
            <div className="flex min-w-0 items-center gap-1.5 overflow-hidden font-mono text-xs">
              <FileCode className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
              <div className="flex min-w-0 items-center gap-1 truncate">
                {breadcrumbs.map((part, idx) => (
                  <React.Fragment key={`${part}-${idx}`}>
                    {idx > 0 && <span className="text-[#71717A]">/</span>}
                    <span
                      className={
                        idx === breadcrumbs.length - 1
                          ? "truncate font-medium text-[#F4F4F5]"
                          : "truncate text-[#71717A]"
                      }
                    >
                      {part}
                    </span>
                  </React.Fragment>
                ))}
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              {hasActiveHighlight && (
                <span className="rounded border border-white/[0.08] bg-[#151517] px-1.5 py-0.5 font-mono text-[10px] text-[#F4F4F5]">
                  L{highlightedRange.startLine}
                  {highlightedRange.endLine && highlightedRange.endLine !== highlightedRange.startLine
                    ? `–${highlightedRange.endLine}`
                    : ""}
                </span>
              )}
              <span className="font-mono text-[10px] uppercase text-[#71717A]">
                {file.language}
              </span>
              <span className="hidden font-mono text-[11px] text-[#71717A] sm:inline">
                {file.total_lines} lines
              </span>
              <motion.button
                type="button"
                whileTap={{ scale: 0.97 }}
                onClick={handleCopy}
                className="inline-flex h-6 items-center gap-1 rounded border border-white/[0.08] bg-[#151517] px-2 text-[11px] font-medium text-[#A1A1AA] transition-colors duration-150 hover:border-white/20 hover:text-[#F4F4F5]"
              >
                {copied ? (
                  <>
                    <Check className="h-3 w-3 text-[#22C55E]" />
                    <span className="text-[#22C55E]">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3 text-[#71717A]" />
                    <span>Copy</span>
                  </>
                )}
              </motion.button>
            </div>
          </>
        ) : (
          <span className="text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA]">
            Source
          </span>
        )}
      </div>

      {/* Editor Body */}
      <div className="relative flex-1 overflow-hidden">
        {loading ? (
          <div className="space-y-2 p-4">
            {Array.from({ length: 14 }).map((_, idx) => (
              <div
                key={idx}
                className="h-3.5 animate-pulse rounded bg-white/[0.05]"
                style={{ width: `${35 + ((idx * 23) % 55)}%` }}
              />
            ))}
          </div>
        ) : error ? (
          <div className="p-4">
            <div className="max-w-md rounded-md border border-[#EF4444]/30 bg-[#EF4444]/10 p-3 text-xs text-red-200">
              <div className="flex items-start gap-2">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#EF4444]" />
                <div>
                  <p className="font-medium text-red-300">Unable to load file</p>
                  <p className="mt-1 text-red-200/80">{error}</p>
                </div>
              </div>
            </div>
          </div>
        ) : !file ? (
          <div className="flex h-full items-center justify-center p-6">
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ type: "spring", stiffness: 420, damping: 32 }}
              className="w-full max-w-[490px] space-y-4"
            >
              <div>
                <h2 className="text-[15px] font-semibold tracking-tight text-[#F4F4F5]">
                  {hasActiveRepo ? "Select a file to inspect" : "Open a repository"}
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-[#A1A1AA]">
                  {hasActiveRepo
                    ? "Choose a file in the explorer or press ⌘K to jump directly to a path."
                    : "Paste a public GitHub URL to clone, parse AST symbols, and browse source."}
                </p>
              </div>

              {!hasActiveRepo && (
                <>
                  {/* Precision Command-Style URL Input Bar with Inline Ingest CTA */}
                  <motion.form
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ type: "spring", stiffness: 420, damping: 32, delay: 0.04 }}
                    onMouseMove={handleNeutralSheenMove}
                    onSubmit={(e) => {
                      e.preventDefault();
                      onQuickIngest?.(quickRepoUrl);
                    }}
                    className="neutral-sheen-border flex h-10 items-center gap-2 rounded-md border border-white/[0.08] bg-[#151517] p-1 pl-3 transition-colors duration-150 focus-within:border-white/25"
                  >
                    <div className="relative flex min-w-0 flex-1 items-center">
                      {!quickRepoUrl && !inputFocused && (
                        <div className="pointer-events-none absolute inset-0 flex items-center font-mono text-xs text-[#71717A]">
                          <span>https://github.com/owner/repo</span>
                          <motion.span
                            animate={{ opacity: [1, 0, 1] }}
                            transition={{ duration: 1.05, repeat: Infinity, ease: "linear" }}
                            className="ml-0.5 inline-block h-3.5 w-[1.5px] bg-[#A1A1AA]"
                          />
                        </div>
                      )}
                      <input
                        type="url"
                        value={quickRepoUrl}
                        onFocus={() => setInputFocused(true)}
                        onBlur={() => setInputFocused(false)}
                        onChange={(e) => onQuickRepoUrlChange?.(e.target.value)}
                        aria-label="GitHub repository URL"
                        className="w-full bg-transparent font-mono text-xs text-[#F4F4F5] outline-none"
                      />
                    </div>

                    <motion.button
                      type="submit"
                      whileHover="hover"
                      whileTap={{ scale: 0.97 }}
                      className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded bg-[#F4F4F5] px-3 text-xs font-medium text-[#0A0A0B] shadow-[inset_0_1px_0_rgba(255,255,255,0.8)] transition-colors duration-150 hover:bg-white"
                    >
                      <span>Ingest</span>
                      <motion.span
                        variants={{ hover: { x: 2 } }}
                        transition={{ type: "spring", stiffness: 500, damping: 30 }}
                      >
                        <ArrowRight className="h-3.5 w-3.5" />
                      </motion.span>
                    </motion.button>
                  </motion.form>

                  {/* Single Flat Line of Understated Sample Repo Links */}
                  <motion.div
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ type: "spring", stiffness: 420, damping: 32, delay: 0.08 }}
                    className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs"
                  >
                    <span className="text-[#71717A]">Examples</span>
                    {SAMPLE_REPOS.map((sample) => (
                      <button
                        key={sample.slug}
                        type="button"
                        onClick={() => {
                          onQuickRepoUrlChange?.(sample.url);
                          onQuickIngest?.(sample.url);
                        }}
                        className="group inline-flex items-center gap-1 font-mono text-[11.5px] text-[#71717A] transition-colors duration-150 hover:text-[#F4F4F5]"
                      >
                        <span>{sample.slug}</span>
                        <ArrowUpRight className="h-3 w-3 transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                      </button>
                    ))}
                  </motion.div>
                </>
              )}
            </motion.div>
          </div>
        ) : (
          <Editor
            height="100%"
            path={file.path}
            language={file.language || "plaintext"}
            value={file.content}
            theme={THEME_NAME}
            beforeMount={defineCarbonTheme}
            onMount={handleEditorMount}
            options={{
              readOnly: true,
              domReadOnly: true,
              minimap: { enabled: false },
              fontSize: 13,
              lineHeight: 20,
              fontFamily: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
              fontLigatures: true,
              scrollBeyondLastLine: false,
              smoothScrolling: true,
              glyphMargin: true,
              folding: true,
              lineNumbersMinChars: 4,
              padding: { top: 10, bottom: 16 },
              renderLineHighlight: "line",
              overviewRulerBorder: false,
            }}
          />
        )}
      </div>
    </div>
  );
}
