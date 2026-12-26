import React, { useEffect, useId, useState } from "react";
import mermaid from "mermaid";
import { Check, Copy, Download, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";

let mermaidInitialized = false;

function ensureMermaidInit() {
  if (mermaidInitialized) return;
  mermaid.initialize({
    startOnLoad: false,
    theme: "base",
    securityLevel: "strict",
    themeVariables: {
      darkMode: true,
      background: "#0A0A0B",
      primaryColor: "#151517",
      primaryTextColor: "#F4F4F5",
      primaryBorderColor: "#3F3F46",
      lineColor: "#A1A1AA",
      secondaryColor: "#0F0F11",
      tertiaryColor: "#151517",
      fontFamily: '"JetBrains Mono", monospace',
      fontSize: "12px",
    },
  });
  mermaidInitialized = true;
}

export default function MermaidBlock({ code = "" }) {
  const reactId = useId().replace(/:/g, "");
  const [svg, setSvg] = useState("");
  const [error, setError] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function renderDiagram() {
      const trimmed = (code || "").trim();
      if (!trimmed) return;
      ensureMermaidInit();
      try {
        await mermaid.parse(trimmed);
        const { svg: renderedSvg } = await mermaid.render(`repolens-mmd-${reactId}`, trimmed);
        if (!cancelled) {
          setSvg(renderedSvg);
          setError(false);
        }
      } catch {
        if (!cancelled) {
          setSvg("");
          setError(true);
        }
      }
    }

    renderDiagram();
    return () => {
      cancelled = true;
    };
  }, [code, reactId]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleDownloadSvg = () => {
    if (!svg) return;
    const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "repolens-diagram.svg";
    link.click();
    URL.revokeObjectURL(url);
  };

  if (error || !svg) {
    return (
      <div className="my-2 overflow-hidden rounded-md border border-white/[0.08] bg-[#0A0A0B]">
        <div className="flex items-center justify-between border-b border-white/[0.07] bg-[#151517] px-2.5 py-1 text-[10.5px] text-[#71717A]">
          <span className="font-mono">mermaid {error ? "(raw fallback)" : "(rendering...)"}</span>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1 text-[#A1A1AA] hover:text-[#F4F4F5]"
          >
            {copied ? <Check className="h-3 w-3 text-[#22C55E]" /> : <Copy className="h-3 w-3" />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
        <pre className="overflow-x-auto p-3 font-mono text-[11px] text-[#A1A1AA]">
          <code>{code}</code>
        </pre>
      </div>
    );
  }

  return (
    <div className="my-2 overflow-hidden rounded-md border border-white/[0.08] bg-[#0A0A0B]">
      <div className="flex items-center justify-between border-b border-white/[0.07] bg-[#151517] px-2.5 py-1 text-[10.5px] text-[#A1A1AA]">
        <span className="font-mono text-[#71717A]">mermaid</span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.15).toFixed(2)))}
            className="rounded p-1 hover:bg-white/[0.06] hover:text-[#F4F4F5]"
            title="Zoom out"
          >
            <ZoomOut className="h-3 w-3" />
          </button>
          <span className="min-w-[36px] text-center font-mono text-[10px] text-[#71717A]">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2, +(z + 0.15).toFixed(2)))}
            className="rounded p-1 hover:bg-white/[0.06] hover:text-[#F4F4F5]"
            title="Zoom in"
          >
            <ZoomIn className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="rounded p-1 hover:bg-white/[0.06] hover:text-[#F4F4F5]"
            title="Reset zoom"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={handleDownloadSvg}
            className="rounded p-1 hover:bg-white/[0.06] hover:text-[#F4F4F5]"
            title="Download SVG"
          >
            <Download className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="rounded p-1 hover:bg-white/[0.06] hover:text-[#F4F4F5]"
            title="Copy Mermaid source"
          >
            {copied ? <Check className="h-3 w-3 text-[#22C55E]" /> : <Copy className="h-3 w-3" />}
          </button>
        </div>
      </div>

      <div className="max-h-96 overflow-auto p-3">
        <div
          style={{ transform: `scale(${zoom})`, transformOrigin: "top left" }}
          className="inline-block min-w-full transition-transform duration-150"
          dangerouslySetInnerHTML={{ __html: svg }}
        />
      </div>
    </div>
  );
}
