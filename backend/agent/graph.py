"""Stage 6: LangGraph cyclic state machine with router, ReAct loop (max 5), and checkpointer."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

try:
    from langchain_core.callbacks.manager import adispatch_custom_event
except ImportError:  # pragma: no cover
    adispatch_custom_event = None

from backend.agent.prompts import FAST_OVERVIEW_PROMPT, SYSTEM_PROMPT
from backend.agent.state import AgentState
from backend.agent.tools import RepoToolContext, build_repo_tools, format_file_tree
from backend.config import Settings, get_settings

CITATION_PATTERN = re.compile(r"\[\[([^\[\]:\n]+):(\d+)(?:-(\d+))?\]\]")

SIMPLE_OVERVIEW_PATTERNS = (
    re.compile(r"\b(overview|summary|summarize|purpose|what does this repo|what is this repo)\b", re.I),
    re.compile(r"\b(folder structure|directory structure|file tree|project structure)\b", re.I),
)
COMPLEX_OVERRIDE_PATTERNS = (
    re.compile(r"\b(diagram|mermaid|flow|middleware|database|auth|jwt|login|affect|impact|depend|where is|how does)\b", re.I),
)
PURE_GREETING_PATTERN = re.compile(
    r"^\s*(?:hi+|hello+|hey+|helo|namaste|good\s+(?:morning|afternoon|evening)"
    r"|kaise\s+ho(?:\s+(?:aap|bhai|bro|yaar|ji))?"
    r"|aap\s+kaise\s+(?:ho|hain)"
    r"|kya\s+haal(?:\s+(?:hai|chal))?"
    r"|how\s+are\s+you(?:\s+doing)?)\s*[!?.]*\s*$",
    re.I,
)


def _has_conversation_history(messages: Optional[Sequence[BaseMessage]]) -> bool:
    if not messages:
        return False
    human_count = 0
    for msg in messages:
        if isinstance(msg, AIMessage):
            return True
        if isinstance(msg, HumanMessage):
            human_count += 1
            if human_count > 1:
                return True
    return False


def is_casual_greeting(
    question: str,
    messages: Optional[Sequence[BaseMessage]] = None,
) -> bool:
    """Return True only for standalone casual greetings without follow-up conversation context.

    Words like 'kaise' or 'kya' in isolation or inside Hinglish sentences
    (e.g., 'Esa kaise ho sakta hai') are never treated as casual greetings.
    """
    if _has_conversation_history(messages):
        return False
    text = (question or "").strip()
    if not text:
        return False
    return bool(PURE_GREETING_PATTERN.match(text))


def classify_question_route(
    question: str,
    messages: Optional[Sequence[BaseMessage]] = None,
) -> Literal["fast_overview", "complex"]:
    """Route standalone repo overview/structure questions to fast path; follow-ups and ambiguous queries to ReAct."""
    if _has_conversation_history(messages):
        return "complex"
    text = (question or "").strip()
    if is_casual_greeting(text, messages=messages):
        return "complex"
    if any(pat.search(text) for pat in COMPLEX_OVERRIDE_PATTERNS):
        return "complex"
    if any(pat.search(text) for pat in SIMPLE_OVERVIEW_PATTERNS):
        return "fast_overview"
    return "complex"


def extract_citation_tags(text: str) -> List[str]:
    """Extract all [[path:start-end]] or [[path:line]] tags from model output."""
    tags: List[str] = []
    for match in CITATION_PATTERN.finditer(text or ""):
        tags.append(match.group(0))
    return tags


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content or "")


TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
TRANSIENT_ERROR_PATTERNS = (
    re.compile(r"\b(503|500|502|504|429)\b"),
    re.compile(r"\b(unavailable|service\s*unavailable|high demand|overloaded)\b", re.I),
    re.compile(r"\b(internal server error|internal error|bad gateway|gateway timeout)\b", re.I),
    re.compile(r"\b(resource_exhausted|temporarily unavailable|try again later)\b", re.I),
    re.compile(r"\b(timed out|timeout|connection reset|remote protocol error)\b", re.I),
)
NON_TRANSIENT_ERROR_PATTERNS = (
    re.compile(r"\b(400|401|403|404)\b"),
    re.compile(r"\b(invalid_argument|not_found|permission_denied|unauthenticated|api_key_invalid)\b", re.I),
)


def is_transient_llm_error(exc: BaseException) -> bool:
    """Return True when an exception represents a temporary Gemini/network spike worth retrying."""
    seen: set[int] = set()
    curr: Optional[BaseException] = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        for attr in ("status_code", "code"):
            raw_code = getattr(curr, attr, None)
            if isinstance(raw_code, int) and raw_code in TRANSIENT_HTTP_CODES:
                return True
            if isinstance(raw_code, int) and raw_code in {400, 401, 403, 404}:
                return False

        class_name = type(curr).__name__
        if class_name in {"ServiceUnavailable", "InternalServerError", "ResourceExhausted", "DeadlineExceeded"}:
            return True

        text = f"{class_name}: {curr}"
        if any(pat.search(text) for pat in TRANSIENT_ERROR_PATTERNS):
            return True
        if any(pat.search(text) for pat in NON_TRANSIENT_ERROR_PATTERNS):
            return False

        curr = curr.__cause__ or curr.__context__
    return False


async def ainvoke_llm_with_retry(
    runnable: Any,
    messages: List[BaseMessage],
    *,
    max_retries: int = 3,
    base_delay: float = 2.0,
    config: Optional[RunnableConfig] = None,
) -> Any:
    """Invoke a LangChain chat runnable with exponential backoff on transient 503/500/429 spikes."""
    attempt = 0
    while True:
        try:
            if config is not None:
                return await runnable.ainvoke(messages, config=config)
            return await runnable.ainvoke(messages)
        except Exception as exc:
            if attempt >= max_retries or not is_transient_llm_error(exc):
                raise
            delay = float(base_delay) * (2 ** attempt)
            attempt += 1
            if adispatch_custom_event is not None:
                try:
                    await adispatch_custom_event(
                        "llm_retry",
                        {
                            "attempt": attempt,
                            "max_retries": max_retries,
                            "delay_seconds": delay,
                            "error": str(exc)[:200],
                        },
                        config=config,
                    )
                except Exception:
                    pass
            await asyncio.sleep(delay)


def create_chat_model(settings: Optional[Settings] = None, use_pro: bool = False) -> ChatGoogleGenerativeAI:
    """Create configured Gemini chat model for runtime agent execution."""
    cfg = settings or get_settings()
    if not cfg.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required to run the LangGraph agent.")
    model_name = cfg.llm_pro_model if use_pro else cfg.llm_fast_model
    kwargs: Dict[str, Any] = {
        "model": model_name,
        "google_api_key": cfg.gemini_api_key,
    }
    if "gemini-3" not in model_name.lower():
        kwargs["temperature"] = 0.1
    return ChatGoogleGenerativeAI(**kwargs)


def _latest_human_text(messages: List[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def build_repolens_graph(
    ctx: RepoToolContext,
    llm: Optional[BaseChatModel] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    max_iterations: Optional[int] = None,
):
    """Compile the RepoLens LangGraph state machine with router, tools, and checkpointer."""
    cfg = ctx.settings
    iter_cap = max_iterations if max_iterations is not None else cfg.max_agent_iterations
    tools = build_repo_tools(ctx)
    base_llm = llm or create_chat_model(cfg)
    llm_with_tools = base_llm.bind_tools(tools)
    memory = checkpointer if checkpointer is not None else MemorySaver()

    async def router_node(state: AgentState) -> Dict[str, Any]:
        msgs = state.get("messages") or []
        question = _latest_human_text(msgs)
        route = classify_question_route(question, messages=msgs)
        trace = list(state.get("trace_steps") or [])
        trace.append({"step": "router", "detail": f"Selected route: {route}"})
        return {"iterations": 0, "trace_steps": trace}

    def route_selector(state: AgentState) -> Literal["fast_overview", "agent"]:
        msgs = state.get("messages") or []
        question = _latest_human_text(msgs)
        return "fast_overview" if classify_question_route(question, messages=msgs) == "fast_overview" else "agent"

    async def fast_overview_node(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
        tree_text = format_file_tree(ctx.valid_files, max_depth=3)
        readme_excerpt = ""
        for candidate in ("README.md", "readme.md", "README.rst"):
            if candidate in ctx.valid_file_set:
                readme_path = ctx.repo_dir / candidate
                if readme_path.is_file():
                    lines = readme_path.read_text(encoding="utf-8", errors="replace").splitlines()[:120]
                    numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, start=1))
                    readme_excerpt = f"\n\n### {candidate} (lines 1-{len(lines)})\n{numbered}"
                break

        sys_msg = SystemMessage(
            content=FAST_OVERVIEW_PROMPT.format(repo_key=ctx.repo_key, commit_sha=ctx.commit_sha)
        )
        context_msg = HumanMessage(
            content=(
                f"Question: {_latest_human_text(state['messages'])}\n\n"
                f"### File Tree\n{tree_text}{readme_excerpt}"
            )
        )
        response = await ainvoke_llm_with_retry(
            base_llm,
            [sys_msg, context_msg],
            max_retries=cfg.llm_max_retries,
            base_delay=cfg.llm_retry_base_delay_seconds,
            config=config,
        )
        content_str = _extract_message_text(response.content)
        trace = list(state.get("trace_steps") or [])
        trace.append({"step": "fast_overview", "detail": "Answered via fast file-tree/README path"})
        return {
            "messages": [response],
            "iterations": 1,
            "citations": extract_citation_tags(content_str),
            "trace_steps": trace,
        }

    async def agent_node(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
        current_iter = int(state.get("iterations") or 0)
        sys_msg = SystemMessage(
            content=SYSTEM_PROMPT.format(repo_key=ctx.repo_key, commit_sha=ctx.commit_sha)
        )
        prompt_messages: List[BaseMessage] = [sys_msg, *state["messages"]]

        trace = list(state.get("trace_steps") or [])

        if current_iter >= iter_cap:
            # Force final synthesis without further tool calls
            force_msg = HumanMessage(
                content=(
                    f"Maximum tool iteration limit ({iter_cap}) reached. "
                    "Provide your best final answer now based strictly on the gathered tool evidence, "
                    "with [[path:start-end]] citations."
                )
            )
            response = await ainvoke_llm_with_retry(
                base_llm,
                [*prompt_messages, force_msg],
                max_retries=cfg.llm_max_retries,
                base_delay=cfg.llm_retry_base_delay_seconds,
                config=config,
            )
            content_str = _extract_message_text(response.content)
            trace.append({"step": "finalize", "detail": f"Reached max iterations ({iter_cap}); forced final answer"})
            return {
                "messages": [response],
                "iterations": current_iter,
                "citations": extract_citation_tags(content_str),
                "trace_steps": trace,
            }

        response = await ainvoke_llm_with_retry(
            llm_with_tools,
            prompt_messages,
            max_retries=cfg.llm_max_retries,
            base_delay=cfg.llm_retry_base_delay_seconds,
            config=config,
        )
        tool_calls = getattr(response, "tool_calls", None) or []
        next_iter = current_iter + 1

        if tool_calls:
            names = ", ".join(tc.get("name", "unknown") for tc in tool_calls)
            trace.append({"step": f"agent_iter_{next_iter}", "detail": f"Requested tools: {names}"})
        else:
            trace.append({"step": f"agent_iter_{next_iter}", "detail": "Generated final cited response"})

        content_str = _extract_message_text(getattr(response, "content", ""))
        return {
            "messages": [response],
            "iterations": next_iter,
            "citations": extract_citation_tags(content_str) if not tool_calls else list(state.get("citations") or []),
            "trace_steps": trace,
        }

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        last_msg = state["messages"][-1] if state["messages"] else None
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return "end"
        if int(state.get("iterations") or 0) >= iter_cap:
            # Let agent_node run once more to force final answer without tools if tool_calls slipped through
            return "tools"
        return "tools"

    tool_node = ToolNode(tools)

    async def execute_tools_node(state: AgentState) -> Dict[str, Any]:
        result = await tool_node.ainvoke(state)
        trace = list(state.get("trace_steps") or [])
        tool_msgs = [m for m in (result.get("messages") or []) if isinstance(m, ToolMessage)]
        for tm in tool_msgs:
            trace.append({"step": f"tool:{tm.name}", "detail": f"Returned {len(str(tm.content))} chars"})
        return {"messages": result.get("messages") or [], "trace_steps": trace}

    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    workflow.add_node("fast_overview", fast_overview_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", execute_tools_node)

    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router",
        route_selector,
        {"fast_overview": "fast_overview", "agent": "agent"},
    )
    workflow.add_edge("fast_overview", END)
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=memory)
