import React, { useCallback, useEffect, useState } from "react";
import { MotionConfig, motion } from "framer-motion";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { ChevronDown, Code2, FolderTree, MessageSquare, Plus, Search } from "lucide-react";
import { fetchFile, fetchHealth, fetchRepos, fetchTree } from "./api/client";
import ChatPanel from "./components/ChatPanel";
import CodeViewer from "./components/CodeViewer";
import CommandPalette from "./components/CommandPalette";
import FileTree from "./components/FileTree";
import IngestModal from "./components/IngestModal";

const MOBILE_TABS = [
  { id: "files", label: "Files", icon: FolderTree },
  { id: "code", label: "Code", icon: Code2 },
  { id: "chat", label: "Chat", icon: MessageSquare },
];

const REPOS_STORAGE_KEY = "repolens:recent_repos";
const ACTIVE_REPO_STORAGE_KEY = "repolens:active_repo";

function loadStoredJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [health, setHealth] = useState({ status: "checking", reachable: true });
  const [repos, setRepos] = useState(() => loadStoredJson(REPOS_STORAGE_KEY, []));
  const [activeRepo, setActiveRepo] = useState(() => loadStoredJson(ACTIVE_REPO_STORAGE_KEY, null));
  const [switcherOpen, setSwitcherOpen] = useState(false);

  const [treeData, setTreeData] = useState({ tree: [], total_files: 0 });
  const [treeLoading, setTreeLoading] = useState(false);
  const [treeError, setTreeError] = useState(null);

  const [selectedPath, setSelectedPath] = useState("");
  const [fileData, setFileData] = useState(null);
  const [fileLoading, setFileLoading] = useState(false);
  const [fileError, setFileError] = useState(null);
  const [highlightedRange, setHighlightedRange] = useState(null);

  const [mobileTab, setMobileTab] = useState("files");
  const [quickRepoUrl, setQuickRepoUrl] = useState("");
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [pendingPrompt, setPendingPrompt] = useState(null);

  const [ingestModalState, setIngestModalState] = useState({
    open: false,
    initialUrl: "",
    autoStart: false,
  });

  const syncReposAndHealth = useCallback(async () => {
    const [h, backendRepos] = await Promise.all([
      fetchHealth(),
      fetchRepos().catch(() => null),
    ]);
    setHealth(h);

    if (Array.isArray(backendRepos) && backendRepos.length > 0) {
      setRepos((prev) => {
        const merged = [...backendRepos];
        for (const item of prev) {
          if (!merged.some((r) => r.repo_key === item.repo_key && r.commit_sha === item.commit_sha)) {
            merged.push(item);
          }
        }
        const trimmed = merged.slice(0, 15);
        try {
          localStorage.setItem(REPOS_STORAGE_KEY, JSON.stringify(trimmed));
        } catch {
          // Ignore storage error
        }
        return trimmed;
      });
      setActiveRepo((prev) => prev || backendRepos[0]);
    }
  }, []);

  useEffect(() => {
    syncReposAndHealth();
    const interval = setInterval(async () => {
      const h = await fetchHealth();
      setHealth(h);
    }, 30000);
    return () => clearInterval(interval);
  }, [syncReposAndHealth]);

  useEffect(() => {
    try {
      if (activeRepo) {
        localStorage.setItem(ACTIVE_REPO_STORAGE_KEY, JSON.stringify(activeRepo));
      }
    } catch {
      // Ignore storage error
    }
  }, [activeRepo]);

  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const loadTreeForRepo = useCallback(async (repo) => {
    if (!repo) return;
    setTreeLoading(true);
    setTreeError(null);
    try {
      const data = await fetchTree(repo.repo_key, repo.commit_sha);
      setTreeData(data);
    } catch (err) {
      setTreeError(err.response?.data?.detail || err.message || "Failed to load tree");
    } finally {
      setTreeLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!activeRepo) return;
    setSelectedPath("");
    setFileData(null);
    setFileError(null);
    setHighlightedRange(null);
    loadTreeForRepo(activeRepo);
  }, [activeRepo, loadTreeForRepo]);

  const handleSelectFile = useCallback(
    async (path, range = null) => {
      if (!activeRepo) return;
      setSelectedPath(path);
      setHighlightedRange(range ? { filePath: path, ...range } : null);
      setMobileTab("code");
      setFileLoading(true);
      setFileError(null);
      try {
        const data = await fetchFile(activeRepo.repo_key, activeRepo.commit_sha, path);
        setFileData(data);
      } catch (err) {
        setFileData(null);
        setFileError(err.response?.data?.detail || err.message || "Failed to load file");
      } finally {
        setFileLoading(false);
      }
    },
    [activeRepo]
  );

  const handleCitationClick = useCallback(
    ({ filePath, startLine, endLine }) => {
      handleSelectFile(filePath, { startLine, endLine });
    },
    [handleSelectFile]
  );

  const openIngestModal = (url = "", autoStart = false) => {
    setIngestModalState({
      open: true,
      initialUrl: url,
      autoStart: Boolean(autoStart && url),
    });
  };

  const handleIngestComplete = (repoSummary) => {
    setRepos((prev) => {
      const filtered = prev.filter(
        (r) => !(r.repo_key === repoSummary.repo_key && r.commit_sha === repoSummary.commit_sha)
      );
      const next = [repoSummary, ...filtered].slice(0, 15);
      try {
        localStorage.setItem(REPOS_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage error
      }
      return next;
    });
    setActiveRepo(repoSummary);
  };

  const healthDotColor =
    health.status === "ok"
      ? "bg-[#22C55E]"
      : health.status === "degraded"
        ? "bg-amber-500"
        : health.status === "checking"
          ? "bg-zinc-500 animate-pulse"
          : "bg-[#EF4444]";

  const healthLabel =
    health.status === "ok"
      ? "Online"
      : health.status === "degraded"
        ? "Degraded"
        : health.status === "checking"
          ? "Checking"
          : "Offline";

  const healthTitle =
    health.status === "ok"
      ? "Backend, Redis & Qdrant connected"
      : health.status === "degraded"
        ? `Redis: ${health.redis?.detail || "?"}, Qdrant: ${health.qdrant?.detail || "?"}`
        : health.status === "checking"
          ? "Checking backend connectivity..."
          : "Backend server unreachable";

  return (
    <MotionConfig reducedMotion="user">
      <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#0A0A0B] text-[#F4F4F5]">
        {/* Top Bar (42px) */}
        <header className="relative z-20 flex h-[42px] shrink-0 items-center justify-between border-b border-white/[0.07] bg-[#0F0F11] px-3">
          <div className="flex min-w-0 items-center gap-2.5">
            {/* Plain White Geometric Mark + Solid White Wordmark */}
            <div className="flex items-center gap-2">
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
                className="shrink-0 text-[#F4F4F5]"
              >
                <rect x="1.5" y="1.5" width="13" height="13" rx="2.5" stroke="currentColor" strokeWidth="1.4" />
                <path d="M5 5.5L7.5 8L5 10.5M8.5 10.5H11" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span className="text-[13px] font-semibold tracking-tight text-[#F4F4F5]">
                RepoLens
              </span>
            </div>

            <span className="text-[#71717A]">/</span>

            {/* Quiet Breadcrumb Repo Selector */}
            <div className="relative min-w-0">
              <button
                type="button"
                onClick={() => repos.length > 0 && setSwitcherOpen((o) => !o)}
                className="flex items-center gap-1.5 rounded px-1.5 py-1 font-mono text-xs text-[#A1A1AA] transition-colors duration-150 hover:bg-[#151517] hover:text-[#F4F4F5]"
              >
                {activeRepo ? (
                  <>
                    <span className="max-w-[150px] truncate sm:max-w-xs">{activeRepo.repo_key}</span>
                    <span className="text-[#71717A]">@{activeRepo.commit_sha.slice(0, 7)}</span>
                  </>
                ) : (
                  <span className="text-[#71717A]">no repository</span>
                )}
                {repos.length > 0 && <ChevronDown className="h-3 w-3 text-[#71717A]" />}
              </button>

              {switcherOpen && repos.length > 0 && (
                <div className="absolute left-0 top-full z-30 mt-1 w-64 rounded-md border border-white/[0.08] bg-[#151517] py-1 shadow-[0_16px_40px_rgba(0,0,0,0.75)]">
                  {repos.map((r) => (
                    <button
                      key={`${r.repo_key}@${r.commit_sha}`}
                      type="button"
                      onClick={() => {
                        setActiveRepo(r);
                        setSwitcherOpen(false);
                      }}
                      className="flex w-full items-center justify-between px-2.5 py-1.5 text-left font-mono text-xs text-[#A1A1AA] transition-colors duration-100 hover:bg-white/[0.06] hover:text-[#F4F4F5]"
                    >
                      <span className="truncate">{r.repo_key}</span>
                      <span className="text-[11px] text-[#71717A]">{r.commit_sha.slice(0, 7)}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Right Controls: Search ⌘K + Plain Status + Crisp White Ingest */}
          <div className="flex shrink-0 items-center gap-3">
            <motion.button
              type="button"
              whileTap={{ scale: 0.97 }}
              onClick={() => setPaletteOpen(true)}
              className="hidden h-7 items-center gap-2 rounded-md border border-white/[0.07] bg-[#151517] px-2 text-[11px] text-[#A1A1AA] transition-colors duration-150 hover:border-white/[0.15] hover:text-[#F4F4F5] sm:inline-flex"
            >
              <Search className="h-3 w-3 text-[#71717A]" />
              <span>Search</span>
              <kbd className="rounded border border-white/[0.08] border-b-2 border-b-zinc-700/80 bg-[#0F0F11] px-1 font-mono text-[10px] text-[#A1A1AA]">
                ⌘K
              </kbd>
            </motion.button>

            <div title={healthTitle} className="hidden items-center gap-1.5 text-[11px] text-[#A1A1AA] md:flex">
              <span className={`h-1.5 w-1.5 rounded-full ${healthDotColor}`} />
              <span>{healthLabel}</span>
            </div>

            <motion.button
              type="button"
              whileTap={{ scale: 0.97 }}
              onClick={() => openIngestModal(quickRepoUrl, false)}
              className="inline-flex h-7 items-center gap-1 rounded bg-[#F4F4F5] px-2.5 text-xs font-medium text-[#0A0A0B] shadow-[inset_0_1px_0_rgba(255,255,255,0.8)] transition-colors duration-150 hover:bg-white"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>Ingest</span>
            </motion.button>
          </div>
        </header>

        {/* Desktop 3-Pane Resizable IDE Workspace (>= 768px) */}
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring", stiffness: 420, damping: 32 }}
          className="hidden min-h-0 flex-1 md:flex"
        >
          <PanelGroup
            direction="horizontal"
            autoSaveId="repolens-workspace-carbon"
            className="h-full w-full"
          >
            <Panel defaultSize={20} minSize={15} maxSize={35} className="h-full overflow-hidden">
              <FileTree
                tree={treeData.tree}
                totalFiles={treeData.total_files}
                selectedPath={selectedPath}
                onSelectFile={(path) => handleSelectFile(path)}
                loading={treeLoading}
                error={treeError}
                onRetry={() => loadTreeForRepo(activeRepo)}
                hasActiveRepo={Boolean(activeRepo)}
              />
            </Panel>

            <PanelResizeHandle className="w-px bg-white/[0.07] transition-colors duration-150 hover:bg-white/25 active:bg-white/40" />

            <Panel defaultSize={40} minSize={25} className="h-full overflow-hidden">
              <CodeViewer
                file={fileData}
                loading={fileLoading}
                error={fileError}
                highlightedRange={highlightedRange}
                hasActiveRepo={Boolean(activeRepo)}
                quickRepoUrl={quickRepoUrl}
                onQuickRepoUrlChange={setQuickRepoUrl}
                onQuickIngest={(url) => openIngestModal(url || quickRepoUrl, true)}
              />
            </Panel>

            <PanelResizeHandle className="w-px bg-white/[0.07] transition-colors duration-150 hover:bg-white/25 active:bg-white/40" />

            <Panel defaultSize={40} minSize={25} className="h-full overflow-hidden">
              <ChatPanel
                activeRepo={activeRepo}
                onCitationClick={handleCitationClick}
                pendingPrompt={pendingPrompt}
                onPendingPromptConsumed={() => setPendingPrompt(null)}
              />
            </Panel>
          </PanelGroup>
        </motion.div>

        {/* Mobile Tabbed Workspace (< 768px) with Shared layoutId Spring Indicator */}
        <div className="flex min-h-0 flex-1 flex-col md:hidden">
          <div className="min-h-0 flex-1 overflow-hidden">
            {mobileTab === "files" && (
              <FileTree
                tree={treeData.tree}
                totalFiles={treeData.total_files}
                selectedPath={selectedPath}
                onSelectFile={(path) => handleSelectFile(path)}
                loading={treeLoading}
                error={treeError}
                onRetry={() => loadTreeForRepo(activeRepo)}
                hasActiveRepo={Boolean(activeRepo)}
              />
            )}
            {mobileTab === "code" && (
              <CodeViewer
                file={fileData}
                loading={fileLoading}
                error={fileError}
                highlightedRange={highlightedRange}
                hasActiveRepo={Boolean(activeRepo)}
                quickRepoUrl={quickRepoUrl}
                onQuickRepoUrlChange={setQuickRepoUrl}
                onQuickIngest={(url) => openIngestModal(url || quickRepoUrl, true)}
              />
            )}
            {mobileTab === "chat" && (
              <ChatPanel
                activeRepo={activeRepo}
                onCitationClick={handleCitationClick}
                pendingPrompt={pendingPrompt}
                onPendingPromptConsumed={() => setPendingPrompt(null)}
              />
            )}
          </div>

          <nav className="grid h-11 shrink-0 grid-cols-3 border-t border-white/[0.07] bg-[#0F0F11]">
            {MOBILE_TABS.map(({ id, label, icon: Icon }) => {
              const active = mobileTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setMobileTab(id)}
                  className={`relative flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium transition-colors duration-150 ${
                    active ? "text-[#F4F4F5]" : "text-[#71717A] hover:text-[#A1A1AA]"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="mobile-tab-indicator"
                      transition={{ type: "spring", stiffness: 500, damping: 36 }}
                      className="absolute inset-x-4 top-0 h-[2px] bg-[#F4F4F5]"
                    />
                  )}
                  <Icon className="h-3.5 w-3.5" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Bottom Status Bar (24px) */}
        <footer className="hidden h-6 shrink-0 items-center justify-between border-t border-white/[0.07] bg-[#0C0C0E] px-3 font-mono text-[10.5px] text-[#71717A] md:flex">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-1.5 w-1.5 rounded-full ${healthDotColor}`} />
              <span>
                {activeRepo
                  ? `${activeRepo.repo_key}@${activeRepo.commit_sha.slice(0, 7)}`
                  : "no active repository"}
              </span>
            </span>
            {activeRepo && (
              <>
                <span className="text-zinc-800">·</span>
                <span>
                  {activeRepo.total_files ?? treeData.total_files} files · {activeRepo.total_chunks ?? 0} chunks
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-2.5">
            <span>gemini-3.5-flash-lite</span>
            <span className="text-zinc-800">·</span>
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="transition-colors duration-150 hover:text-[#F4F4F5]"
            >
              Ctrl+K
            </button>
          </div>
        </footer>

        {/* Raycast-style Command Palette */}
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          repos={repos}
          activeRepo={activeRepo}
          tree={treeData.tree}
          onSelectRepo={(r) => setActiveRepo(r)}
          onSelectFile={(path) => handleSelectFile(path)}
          onTriggerIngest={() => openIngestModal(quickRepoUrl, false)}
          onTriggerAction={(prompt) => {
            setPendingPrompt(prompt);
            setMobileTab("chat");
          }}
          onRefresh={syncReposAndHealth}
        />

        {/* Live SSE Repository Ingestion Modal */}
        <IngestModal
          open={ingestModalState.open}
          initialUrl={ingestModalState.initialUrl}
          autoStart={ingestModalState.autoStart}
          onClose={() => setIngestModalState((prev) => ({ ...prev, open: false }))}
          onIngestComplete={handleIngestComplete}
        />
      </div>
    </MotionConfig>
  );
}
