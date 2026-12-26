import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  BookOpen,
  CornerDownLeft,
  FileCode2,
  FolderGit2,
  GitBranch,
  Plus,
  RefreshCw,
  Search,
} from "lucide-react";

function flattenFiles(nodes, acc = []) {
  for (const node of nodes || []) {
    if (node.type === "file") {
      acc.push(node.path);
    } else if (node.type === "dir" && node.children) {
      flattenFiles(node.children, acc);
    }
  }
  return acc;
}

export default function CommandPalette({
  open,
  onClose,
  repos = [],
  activeRepo = null,
  tree = [],
  onSelectRepo,
  onSelectFile,
  onTriggerIngest,
  onTriggerAction,
  onRefresh,
}) {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      setSelectedIndex(0);
      const raf = requestAnimationFrame(() => inputRef.current?.focus());
      return () => cancelAnimationFrame(raf);
    }
  }, [open]);

  const allFiles = useMemo(() => flattenFiles(tree), [tree]);

  const items = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = [
      {
        id: "action-ingest",
        group: "Actions",
        label: "Ingest GitHub Repository",
        hint: "Clone & index",
        icon: Plus,
        run: () => onTriggerIngest?.(),
      },
      {
        id: "action-refresh",
        group: "Actions",
        label: "Refresh Health & Repositories",
        hint: "Sync status",
        icon: RefreshCw,
        run: () => onRefresh?.(),
      },
    ];

    if (activeRepo) {
      list.push(
        {
          id: "action-arch",
          group: "Actions",
          label: "Generate Architecture Diagram",
          hint: activeRepo.repo_key,
          icon: GitBranch,
          run: () => onTriggerAction?.("Generate the architecture diagram of this repository."),
        },
        {
          id: "action-guide",
          group: "Actions",
          label: "Generate Onboarding Guide",
          hint: activeRepo.repo_key,
          icon: BookOpen,
          run: () => onTriggerAction?.("Generate an onboarding guide for this repository."),
        }
      );
    }

    for (const r of repos) {
      list.push({
        id: `repo-${r.repo_key}-${r.commit_sha}`,
        group: "Repositories",
        label: r.repo_key,
        hint: `@${r.commit_sha.slice(0, 7)}`,
        icon: FolderGit2,
        run: () => onSelectRepo?.(r),
      });
    }

    for (const filePath of allFiles.slice(0, 200)) {
      list.push({
        id: `file-${filePath}`,
        group: "Files",
        label: filePath,
        hint: "Open file",
        icon: FileCode2,
        run: () => onSelectFile?.(filePath),
      });
    }

    if (!q) return list.slice(0, 14);
    return list
      .filter(
        (item) =>
          item.label.toLowerCase().includes(q) ||
          item.group.toLowerCase().includes(q) ||
          item.hint.toLowerCase().includes(q)
      )
      .slice(0, 16);
  }, [query, repos, activeRepo, allFiles, onTriggerIngest, onRefresh, onTriggerAction, onSelectRepo, onSelectFile]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  const handleKeyDown = (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIndex((idx) => (items.length ? (idx + 1) % items.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIndex((idx) => (items.length ? (idx - 1 + items.length) % items.length : 0));
    } else if (e.key === "Enter" && items[selectedIndex]) {
      e.preventDefault();
      items[selectedIndex].run();
      onClose();
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 pt-[14vh] backdrop-blur-[2px]"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: -6 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: -6 }}
            transition={{ type: "spring", stiffness: 460, damping: 34 }}
            onKeyDown={handleKeyDown}
            className="w-full max-w-lg overflow-hidden rounded-lg border border-white/[0.08] bg-[#151517] shadow-[0_24px_60px_rgba(0,0,0,0.75)]"
          >
            <div className="flex items-center gap-2.5 border-b border-white/[0.07] px-3.5 py-2.5">
              <Search className="h-4 w-4 shrink-0 text-[#71717A]" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Type a command, repository, or file..."
                className="w-full bg-transparent text-[13px] text-[#F4F4F5] placeholder-[#71717A] outline-none"
              />
              <kbd className="rounded border border-white/[0.08] border-b-2 border-b-zinc-700/80 bg-[#0F0F11] px-1.5 py-0.5 font-mono text-[10px] text-[#A1A1AA]">
                Esc
              </kbd>
            </div>

            <div className="max-h-80 overflow-y-auto p-1.5">
              {items.length === 0 ? (
                <div className="py-8 text-center text-xs text-[#71717A]">
                  No matching commands or files.
                </div>
              ) : (
                items.map((item, idx) => {
                  const Icon = item.icon;
                  const active = idx === selectedIndex;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseEnter={() => setSelectedIndex(idx)}
                      onClick={() => {
                        item.run();
                        onClose();
                      }}
                      className={`relative flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left transition-colors duration-100 ${
                        active ? "text-[#F4F4F5]" : "text-[#A1A1AA] hover:text-[#F4F4F5]"
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="palette-active-row"
                          transition={{ type: "spring", stiffness: 500, damping: 36 }}
                          className="absolute inset-0 rounded-md bg-white/[0.07]"
                        />
                      )}
                      <span className="relative z-10 flex min-w-0 items-center gap-2.5">
                        <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? "text-[#F4F4F5]" : "text-[#71717A]"}`} />
                        <span className="truncate text-xs font-medium">{item.label}</span>
                      </span>
                      <span className="relative z-10 flex shrink-0 items-center gap-2">
                        <span className="font-mono text-[10px] text-[#71717A]">{item.hint}</span>
                        {active && (
                          <kbd className="rounded border border-white/[0.08] border-b-2 border-b-zinc-700/80 bg-[#0F0F11] px-1 py-0.5 text-[#A1A1AA]">
                            <CornerDownLeft className="h-2.5 w-2.5" />
                          </kbd>
                        )}
                      </span>
                    </button>
                  );
                })
              )}
            </div>

            <div className="flex items-center justify-between border-t border-white/[0.07] bg-[#0F0F11] px-3 py-1.5 font-mono text-[10px] text-[#71717A]">
              <span>↑↓ Navigate · ↵ Run</span>
              <span>⌘K</span>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
