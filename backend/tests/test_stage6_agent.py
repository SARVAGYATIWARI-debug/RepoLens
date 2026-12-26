"""Unit tests for Stage 6: LangGraph state, prompts, 5 tools, router, ReAct loop & checkpointer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Sequence
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from qdrant_client import models

from backend.agent.graph import (
    build_repolens_graph,
    classify_question_route,
    is_casual_greeting,
    is_transient_llm_error,
)
from backend.agent.prompts import SYSTEM_PROMPT
from backend.agent.state import AgentState
from backend.agent.tools import RepoToolContext, build_repo_tools
from backend.config import Settings
from backend.ingestion.graph_builder import DependencyGraph


class ScriptedMockChatModel(BaseChatModel):
    """Deterministic async mock chat model supporting bind_tools for LangGraph tests."""

    responses: List[AIMessage]
    call_index: int = 0
    seen_messages: List[List[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-mock"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedMockChatModel":
        return self

    def _generate(self, messages: List[BaseMessage], stop: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Use async invocation")

    async def _agenerate(self, messages: List[BaseMessage], stop: Any = None, **kwargs: Any) -> ChatResult:
        self.seen_messages.append(list(messages))
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        msg = self.responses[idx].model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _build_sample_repo(tmp_path: Path) -> RepoToolContext:
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "README.md").write_text("# Demo Repo\nAuthentication service.\n", encoding="utf-8")
    (tmp_path / "src" / "auth" / "jwt.py").write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('ok')\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "main.py").write_text(
        "from src.auth.jwt import verify_token\n\ndef handle(t):\n    return verify_token(t)\n",
        encoding="utf-8",
    )
    # File on disk NOT in valid_files (simulating ignored/unindexed file)
    (tmp_path / "secret.txt").write_text("do_not_expose", encoding="utf-8")

    graph = DependencyGraph(
        forward={"src/main.py": ["src/auth/jwt.py"]},
        reverse={"src/auth/jwt.py": ["src/main.py"]},
        external={"src/main.py": []},
    )
    return RepoToolContext(
        repo_key="owner/demo",
        commit_sha="deadbeef1234",
        repo_dir=tmp_path,
        valid_files=["README.md", "src/auth/jwt.py", "src/main.py"],
        settings=Settings(_env_file=None),
        dependency_graph=graph,
    )


def test_prompts_and_state_contract() -> None:
    assert "[[relative/path/to/file.ext:start-end]]" in SYSTEM_PROMPT
    assert "UNTRUSTED DATA" in SYSTEM_PROMPT
    assert set(AgentState.__annotations__.keys()) == {
        "messages",
        "repo_key",
        "commit_sha",
        "iterations",
        "citations",
        "trace_steps",
    }


def test_question_router_classification() -> None:
    assert classify_question_route("Give me an overview of this repository") == "fast_overview"
    assert classify_question_route("Show the folder structure") == "fast_overview"
    assert classify_question_route("Where is JWT authentication implemented?") == "complex"
    assert classify_question_route("Generate the architecture diagram of this repository") == "complex"


async def test_all_five_tools_and_error_handling(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)

    # Wire mocked Qdrant + embedders for hybrid_search
    qdrant_mock = AsyncMock()
    qdrant_mock.query_points = AsyncMock(
        return_value=SimpleNamespace(
            points=[
                SimpleNamespace(
                    score=0.95,
                    payload={
                        "repo_key": "owner/demo",
                        "commit_sha": "deadbeef1234",
                        "file_path": "src/auth/jwt.py",
                        "symbol_name": "verify_token",
                        "node_type": "function",
                        "file_type": "code",
                        "language": "python",
                        "start_line": 1,
                        "end_line": 2,
                        "imports": [],
                        "text": "def verify_token(token: str) -> bool: ...",
                    },
                )
            ]
        )
    )
    dense_mock = AsyncMock()
    dense_mock.embed_batch = AsyncMock(return_value=[[0.1, 0.2]])
    sparse_mock = AsyncMock()
    sparse_mock.embed_batch = AsyncMock(return_value=[models.SparseVector(indices=[1], values=[1.0])])

    ctx.qdrant_client = qdrant_mock
    ctx.dense_embedder = dense_mock
    ctx.sparse_embedder = sparse_mock

    tools = {t.name: t for t in build_repo_tools(ctx)}
    assert set(tools.keys()) == {
        "get_file_tree",
        "hybrid_search",
        "read_file_lines",
        "find_references",
        "get_dependency_graph",
    }

    # 1. get_file_tree
    tree_ok = await tools["get_file_tree"].ainvoke({"repo_key": "owner/demo", "max_depth": 3})
    assert "src/\n  auth/\n    jwt.py\n  main.py\nREADME.md" in tree_ok
    tree_wrong_repo = await tools["get_file_tree"].ainvoke({"repo_key": "other/repo", "max_depth": 3})
    assert "Repository mismatch" in tree_wrong_repo

    # 2. hybrid_search
    search_ok = await tools["hybrid_search"].ainvoke({"query": "verify_token"})
    assert "[[src/auth/jwt.py:1-2]]" in search_ok
    search_empty = await tools["hybrid_search"].ainvoke({"query": "   "})
    assert "cannot be empty" in search_empty

    # 3. read_file_lines (valid, traversal, unindexed)
    read_ok = await tools["read_file_lines"].ainvoke({"file_path": "src/auth/jwt.py", "start_line": 1, "end_line": 2})
    assert "1: def verify_token" in read_ok
    read_trav = await tools["read_file_lines"].ainvoke({"file_path": "../secret.txt", "start_line": 1, "end_line": 2})
    assert "not found" in read_trav.lower() or "denied" in read_trav.lower()
    read_unindexed = await tools["read_file_lines"].ainvoke({"file_path": "secret.txt", "start_line": 1, "end_line": 1})
    assert "File not found in indexed repository" in read_unindexed

    # 4. find_references (pure-Python fallback when rg is absent)
    with patch("backend.agent.tools.shutil.which", return_value=None):
        refs = await tools["find_references"].ainvoke({"symbol": "verify_token"})
    assert "src/auth/jwt.py:1:" in refs
    assert "src/main.py:1:" in refs
    assert "secret.txt" not in refs

    # 5. get_dependency_graph (forward + reverse)
    dep_out = await tools["get_dependency_graph"].ainvoke({"file_path": "src/auth/jwt.py"})
    assert "Imported by (dependents): src/main.py" in dep_out


async def test_graph_fast_overview_route(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    llm = ScriptedMockChatModel(
        responses=[AIMessage(content="This is a demo auth repo [[README.md:1-2]].")]
    )
    graph = build_repolens_graph(ctx, llm=llm)

    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Give me an overview of this repository")],
            "repo_key": ctx.repo_key,
            "commit_sha": ctx.commit_sha,
            "iterations": 0,
            "citations": [],
            "trace_steps": [],
        },
        config={"configurable": {"thread_id": "t-fast"}},
    )

    assert "[[README.md:1-2]]" in result["messages"][-1].content
    assert result["citations"] == ["[[README.md:1-2]]"]
    assert any(step["step"] == "fast_overview" for step in result["trace_steps"])


async def test_graph_react_loop_and_memory_saver(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    llm = ScriptedMockChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "read_file_lines",
                        "args": {"file_path": "src/auth/jwt.py", "start_line": 1, "end_line": 2},
                    }
                ],
            ),
            AIMessage(content="JWT verification is in [[src/auth/jwt.py:1-2]]."),
            AIMessage(content="Yes, `handle` calls it in [[src/main.py:3-4]]."),
        ]
    )
    graph = build_repolens_graph(ctx, llm=llm)
    config = {"configurable": {"thread_id": "t-react"}}

    res1 = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Where is JWT authentication implemented?")],
            "repo_key": ctx.repo_key,
            "commit_sha": ctx.commit_sha,
            "iterations": 0,
            "citations": [],
            "trace_steps": [],
        },
        config=config,
    )
    assert "[[src/auth/jwt.py:1-2]]" in res1["messages"][-1].content
    assert res1["iterations"] == 2
    assert any(s["step"] == "tool:read_file_lines" for s in res1["trace_steps"])

    # Second turn on same thread_id should retain prior messages via MemorySaver
    res2 = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Which function calls it?")],
            "repo_key": ctx.repo_key,
            "commit_sha": ctx.commit_sha,
            "iterations": 0,
            "citations": [],
            "trace_steps": [],
        },
        config=config,
    )
    assert "[[src/main.py:3-4]]" in res2["messages"][-1].content
    assert len(res2["messages"]) >= 5


async def test_graph_enforces_max_iterations_cap(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    loop_tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_loop",
                "name": "get_file_tree",
                "args": {"repo_key": "owner/demo", "max_depth": 2},
            }
        ],
    )
    llm = ScriptedMockChatModel(
        responses=[
            loop_tool_call,
            loop_tool_call,
            AIMessage(content="Final forced answer [[src/main.py:1-4]]."),
        ]
    )
    graph = build_repolens_graph(ctx, llm=llm, max_iterations=2)

    res = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Trace the entire login flow")],
            "repo_key": ctx.repo_key,
            "commit_sha": ctx.commit_sha,
            "iterations": 0,
            "citations": [],
            "trace_steps": [],
        },
        config={"configurable": {"thread_id": "t-cap"}},
    )
    assert res["iterations"] == 2
    assert "Final forced answer" in res["messages"][-1].content
    assert any(step["step"] == "finalize" for step in res["trace_steps"])


class FlakyMockChatModel(BaseChatModel):
    """Async mock chat model that raises scripted exceptions before succeeding."""

    outcomes: List[Any]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky-mock"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FlakyMockChatModel":
        return self

    def _generate(self, messages: List[BaseMessage], stop: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Use async invocation")

    async def _agenerate(self, messages: List[BaseMessage], stop: Any = None, **kwargs: Any) -> ChatResult:
        idx = min(self.call_count, len(self.outcomes) - 1)
        self.call_count += 1
        outcome = self.outcomes[idx]
        if isinstance(outcome, BaseException):
            raise outcome
        msg = outcome.model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_is_transient_llm_error_classification() -> None:
    assert is_transient_llm_error(RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand."))
    assert is_transient_llm_error(RuntimeError("500 INTERNAL: Internal error encountered."))
    assert is_transient_llm_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not is_transient_llm_error(RuntimeError("404 NOT_FOUND: Model not found."))
    assert not is_transient_llm_error(ValueError("400 INVALID_ARGUMENT"))


async def test_llm_retry_exponential_backoff_recovers_from_503_and_500(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    llm = FlakyMockChatModel(
        outcomes=[
            RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand."),
            RuntimeError("503 UNAVAILABLE: Service unavailable."),
            RuntimeError("500 INTERNAL: Internal server error."),
            AIMessage(content="Recovered answer citing [[src/auth/jwt.py:1-2]]."),
        ]
    )
    graph = build_repolens_graph(ctx, llm=llm)
    sleeps: List[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with patch("backend.agent.graph.asyncio.sleep", side_effect=fake_sleep):
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Where is JWT authentication implemented?")],
                "repo_key": ctx.repo_key,
                "commit_sha": ctx.commit_sha,
                "iterations": 0,
                "citations": [],
                "trace_steps": [],
            },
            config={"configurable": {"thread_id": "t-retry-ok"}},
        )

    assert llm.call_count == 4
    assert sleeps == [2.0, 4.0, 8.0]
    assert "Recovered answer" in res["messages"][-1].content


async def test_llm_retry_does_not_retry_non_transient_404(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    llm = FlakyMockChatModel(
        outcomes=[RuntimeError("404 NOT_FOUND: models/missing is not available.")]
    )
    graph = build_repolens_graph(ctx, llm=llm)
    sleeps: List[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with patch("backend.agent.graph.asyncio.sleep", side_effect=fake_sleep):
        with pytest.raises(RuntimeError, match="404 NOT_FOUND"):
            await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Where is JWT authentication implemented?")],
                    "repo_key": ctx.repo_key,
                    "commit_sha": ctx.commit_sha,
                    "iterations": 0,
                    "citations": [],
                    "trace_steps": [],
                },
                config={"configurable": {"thread_id": "t-retry-404"}},
            )

    assert llm.call_count == 1
    assert sleeps == []


async def test_llm_retry_exhausts_after_max_retries(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    llm = FlakyMockChatModel(
        outcomes=[
            RuntimeError("503 UNAVAILABLE: high demand"),
            RuntimeError("503 UNAVAILABLE: high demand"),
            RuntimeError("503 UNAVAILABLE: high demand"),
            RuntimeError("503 UNAVAILABLE: high demand"),
        ]
    )
    graph = build_repolens_graph(ctx, llm=llm)
    sleeps: List[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with patch("backend.agent.graph.asyncio.sleep", side_effect=fake_sleep):
        with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
            await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Where is JWT authentication implemented?")],
                    "repo_key": ctx.repo_key,
                    "commit_sha": ctx.commit_sha,
                    "iterations": 0,
                    "citations": [],
                    "trace_steps": [],
                },
                config={"configurable": {"thread_id": "t-retry-exhaust"}},
            )

    assert llm.call_count == 4
    assert sleeps == [2.0, 4.0, 8.0]


def test_hinglish_greeting_vs_followup_classification() -> None:
    assert is_casual_greeting("hi")
    assert is_casual_greeting("Hello!")
    assert is_casual_greeting("kaise ho")
    assert is_casual_greeting("kya haal hai?")

    # Never treat 'kaise' or 'kya' in isolation or Hinglish follow-ups as casual greetings
    assert not is_casual_greeting("kaise")
    assert not is_casual_greeting("kya")
    assert not is_casual_greeting("Esa kaise ho sakta hai")
    assert not is_casual_greeting("ye kyun hua")
    assert not is_casual_greeting("how does that work")

    prior_turn = [
        HumanMessage(content="Generate architecture diagram"),
        AIMessage(content="```mermaid\ngraph TD\nA-->B\n```\nVerified in [[src/main.py:1-4]]."),
    ]
    assert not is_casual_greeting("kaise ho", messages=prior_turn)
    assert classify_question_route("Esa kaise ho sakta hai") == "complex"
    assert classify_question_route("Esa kaise ho sakta hai", messages=prior_turn) == "complex"
    assert classify_question_route("Give me an overview of this", messages=prior_turn) == "complex"
    assert "Esa kaise ho sakta hai" in SYSTEM_PROMPT


async def test_hinglish_followup_routes_to_agent_with_history(tmp_path: Path) -> None:
    ctx = _build_sample_repo(tmp_path)
    llm = ScriptedMockChatModel(
        seen_messages=[],
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_followup",
                        "name": "read_file_lines",
                        "args": {"file_path": "src/main.py", "start_line": 1, "end_line": 4},
                    }
                ],
            ),
            AIMessage(content="handle() directly calls verify_token() in [[src/main.py:3-4]]."),
        ],
    )
    graph = build_repolens_graph(ctx, llm=llm)
    prior_diagram = "```mermaid\ngraph LR\nMain-->JWT\n```\nSee [[src/main.py:1-4]]."

    res = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="Generate architecture diagram"),
                AIMessage(content=prior_diagram),
                HumanMessage(content="Esa kaise ho sakta hai"),
            ],
            "repo_key": ctx.repo_key,
            "commit_sha": ctx.commit_sha,
            "iterations": 0,
            "citations": [],
            "trace_steps": [],
        },
        config={"configurable": {"thread_id": "t-hinglish-followup"}},
    )

    assert any(s["step"] == "router" and "complex" in s["detail"] for s in res["trace_steps"])
    assert any(s["step"] == "tool:read_file_lines" for s in res["trace_steps"])
    assert "[[src/main.py:3-4]]" in res["messages"][-1].content
    first_prompt_text = "\n".join(str(m.content) for m in llm.seen_messages[0])
    assert "graph LR" in first_prompt_text
    assert "Esa kaise ho sakta hai" in first_prompt_text
