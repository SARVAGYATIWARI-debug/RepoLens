"""LangGraph AgentState definition."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State passed across nodes in the RepoLens LangGraph state machine."""

    messages: Annotated[List[BaseMessage], add_messages]
    repo_key: str
    commit_sha: str
    iterations: int
    citations: List[str]
    trace_steps: List[Dict[str, Any]]
