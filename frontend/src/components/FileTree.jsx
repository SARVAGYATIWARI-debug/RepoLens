import React, { useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  FileCode2,
  FileJson,
  FileText,
  Folder,
  FolderOpen,
  RefreshCw,
  Search,
  X,
} from "lucide-react";

const SKELETON_ROWS = [
  { indent: 0, width: "54%" },
  { indent: 1, width: "68%" },
  { indent: 1, width: "48%" },
  { indent: 2, width: "60%" },
  { indent: 2, width: "44%" },
  { indent: 0, width: "58%" },
  { indent: 1, width: "50%" },
  { indent: 0, width: "42%" },
];

function getFileIcon(filename) {
  const ext = filename.includes(".") ? filename.split(".").pop().toLowerCase() : "";
  if (ext === "json") return FileJson;
  if (["md", "yaml", "yml", "toml"].includes(ext)) return FileText;
  return FileCode2;
}

function filterTreeNodes(nodes, query) {
  if (!query.trim()) return nodes;
  const q = query.trim().toLowerCase();
  const result = [];
  for (const node of nodes) {
    if (node.type === "file") {
      if (node.path.toLowerCase().includes(q) || node.name.toLowerCase().includes(q)) {
        result.push(node);
      }
    } else if (node.type === "dir") {
      const filteredChildren = filterTreeNodes(node.children || [], query);
      if (filteredChildren.length > 0 || node.name.toLowerCase().includes(q)) {
        result.push({ ...node, children: filteredChildren });
      }
    }
  }
  return result;
}

function TreeRow({ node, depth, selectedPath, onSelectFile, expandedDirs, onToggleDir, forceExpand }) {
  const isDir = node.type === "dir";
  const isExpanded = forceExpand || expandedDirs.has(node.path);
  const isActive = !isDir && selectedPath === node.path;

  if (isDir) {
    return (
      <div>
        <button
          type="button"
          onClick={() => onToggleDir(node.path)}
          style={{ paddingLeft: `${depth * 12 + 8}px` }}
          className="group flex h-6.5 w-full items-center gap-1.5 pr-2 text-left text-[12px] text-[#A1A1AA] transition-colors duration-100 hover:bg-white/[0.04] hover:text-[#F4F4F5]"
        >
          <span className="text-[#71717A] group-hover:text-[#A1A1AA]">
            {isExpanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </span>
          {isExpanded ? (
            <FolderOpen className="h-3.5 w-3.5 shrink-0 text-[#A1A1AA]" />
          ) : (
            <Folder className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
          )}
          <span className="truncate font-medium">{node.name}</span>
        </button>
        {isExpanded && node.children && (
          <div>
            {node.children.map((child) => (
              <TreeRow
                key={child.path}
                node={child}
                depth={depth + 1}
                selectedPath={selectedPath}
                onSelectFile={onSelectFile}
                expandedDirs={expandedDirs}
                onToggleDir={onToggleDir}
                forceExpand={forceExpand}
              />
            ))}
          </div>
        )}
      </div>
    );
  }

  const Icon = getFileIcon(node.name);

  return (
    <button
      type="button"
      onClick={() => onSelectFile(node.path)}
      style={{ paddingLeft: `${depth * 12 + 24}px` }}
      className={`group relative flex h-6.5 w-full items-center gap-1.5 pr-2.5 text-left text-[12px] transition-colors duration-100 ${
        isActive ? "text-[#F4F4F5]" : "text-[#A1A1AA] hover:bg-white/[0.04] hover:text-[#F4F4F5]"
      }`}
    >
      {isActive && (
        <motion.span
          layoutId="active-file-indicator"
          transition={{ type: "spring", stiffness: 480, damping: 36 }}
          className="absolute inset-0 bg-white/[0.06]"
        >
          <span className="absolute inset-y-0 left-0 w-[2px] bg-[#F4F4F5]" />
        </motion.span>
      )}
      <Icon className={`relative z-10 h-3.5 w-3.5 shrink-0 ${isActive ? "text-[#F4F4F5]" : "text-[#71717A]"}`} />
      <span className="relative z-10 truncate font-mono text-[11.5px]">{node.name}</span>
    </button>
  );
}

export default function FileTree({
  tree = [],
  totalFiles = 0,
  selectedPath = "",
  onSelectFile,
  loading = false,
  error = null,
  onRetry,
  hasActiveRepo = false,
}) {
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedDirs, setExpandedDirs] = useState(() => new Set(["src", "backend", "frontend"]));

  const filteredTree = useMemo(() => filterTreeNodes(tree, searchQuery), [tree, searchQuery]);
  const forceExpand = searchQuery.trim().length > 0;

  const handleToggleDir = (dirPath) => {
    setExpandedDirs((prev) => {
      const next = new Set(prev);
      if (next.has(dirPath)) next.delete(dirPath);
      else next.add(dirPath);
      return next;
    });
  };

  return (
    <div className="flex h-full flex-col bg-[#0F0F11]">
      {/* Header */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-white/[0.07] px-3">
        <span className="text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA]">
          Files
        </span>
        {hasActiveRepo && (
          <span className="font-mono text-[11px] text-[#71717A]">
            {totalFiles}
          </span>
        )}
      </div>

      {/* Sticky Search Input */}
      <div className="border-b border-white/[0.07] p-2">
        <div className="relative flex items-center">
          <Search className="pointer-events-none absolute left-2 h-3.5 w-3.5 text-[#71717A]" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter files..."
            disabled={!hasActiveRepo}
            className="h-7 w-full rounded-md border border-white/[0.07] bg-[#0A0A0B] pl-7 pr-6 text-xs text-[#F4F4F5] placeholder-[#71717A] outline-none transition-colors duration-150 focus:border-white/25 disabled:cursor-not-allowed disabled:opacity-50"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              className="absolute right-1.5 rounded p-0.5 text-[#71717A] hover:text-[#F4F4F5]"
              aria-label="Clear filter"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>
      </div>

      {/* Tree Content */}
      <div className="flex-1 overflow-y-auto py-1">
        {loading ? (
          <div className="space-y-1.5 p-2.5">
            {Array.from({ length: 9 }).map((_, idx) => (
              <div
                key={idx}
                className="h-4 animate-pulse rounded bg-white/[0.06]"
                style={{ width: `${60 + ((idx * 17) % 34)}%`, marginLeft: `${(idx % 3) * 8}px` }}
              />
            ))}
          </div>
        ) : error ? (
          <div className="m-2.5 rounded-md border border-[#EF4444]/30 bg-[#EF4444]/10 p-2.5 text-xs text-red-200">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#EF4444]" />
              <div className="flex-1 space-y-1.5">
                <p className="font-medium text-red-300">Failed to load tree</p>
                <p className="text-[11px] text-red-200/80">{error}</p>
                {onRetry && (
                  <button
                    type="button"
                    onClick={onRetry}
                    className="inline-flex items-center gap-1 rounded border border-[#EF4444]/30 bg-[#EF4444]/15 px-2 py-0.5 text-[11px] font-medium text-red-200 hover:bg-[#EF4444]/25"
                  >
                    <RefreshCw className="h-3 w-3" />
                    Retry
                  </button>
                )}
              </div>
            </div>
          </div>
        ) : !hasActiveRepo ? (
          <div className="px-3 py-3">
            <div className="flex items-center justify-between text-xs text-[#71717A]">
              <span>No repository open</span>
              <kbd className="rounded border border-white/[0.08] border-b-2 border-b-zinc-700/80 bg-[#151517] px-1.5 py-0.5 font-mono text-[10px] text-[#A1A1AA]">
                ⌘K
              </kbd>
            </div>
            <div className="fade-mask-b mt-4 space-y-2 opacity-15">
              {SKELETON_ROWS.map((row, idx) => (
                <div
                  key={idx}
                  className="h-2.5 rounded bg-zinc-400"
                  style={{ width: row.width, marginLeft: `${row.indent * 12}px` }}
                />
              ))}
            </div>
          </div>
        ) : filteredTree.length === 0 ? (
          <div className="px-3 py-4 text-xs text-[#71717A]">
            No matches for <span className="font-mono text-[#A1A1AA]">"{searchQuery}"</span>
          </div>
        ) : (
          filteredTree.map((node) => (
            <TreeRow
              key={node.path}
              node={node}
              depth={0}
              selectedPath={selectedPath}
              onSelectFile={onSelectFile}
              expandedDirs={expandedDirs}
              onToggleDir={handleToggleDir}
              forceExpand={forceExpand}
            />
          ))
        )}
      </div>
    </div>
  );
}
