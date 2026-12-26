"""Unit tests for Stage 3: Tree-sitter AST chunking, line numbers, splits, and contextual headers."""

from __future__ import annotations

from pathlib import Path

from backend.ingestion.phase2_index import (
    chunk_code_file,
    chunk_markdown_file,
    chunk_repository_files,
)


def test_python_ast_chunking_and_exact_lines() -> None:
    code = (
        "import os\n"
        "from fastapi import APIRouter\n"
        "\n"
        "def verify_token(token: str) -> bool:\n"
        '    """Check JWT token."""\n'
        "    return bool(token)\n"
        "\n"
        "@router_decorator\n"
        "class AuthService:\n"
        "    def login(self) -> str:\n"
        '        return "ok"\n'
    )
    chunks = chunk_code_file("owner/repo", "sha1", "src/auth.py", code, "python")
    assert len(chunks) == 2

    fn_chunk, cls_chunk = chunks
    assert fn_chunk.symbol_name == "verify_token"
    assert fn_chunk.node_type == "function"
    assert fn_chunk.start_line == 4
    assert fn_chunk.end_line == 6
    assert fn_chunk.imports == ["os", "fastapi"]
    assert "File: src/auth.py\nScope: verify_token\nImports: os, fastapi\nLines: 4-6\n---\n" in fn_chunk.text
    assert fn_chunk.raw_code.splitlines()[0] == "def verify_token(token: str) -> bool:"

    assert cls_chunk.symbol_name == "AuthService"
    assert cls_chunk.node_type == "class"
    assert cls_chunk.start_line == 8
    assert cls_chunk.end_line == 11


def test_js_ts_tsx_arrow_functions_and_exports() -> None:
    ts_code = (
        "import axios from 'axios';\n"
        "\n"
        "export interface User {\n"
        "  id: string;\n"
        "}\n"
        "\n"
        "export const fetchUser = async (id: string) => {\n"
        "  return axios.get(`/users/${id}`);\n"
        "};\n"
    )
    chunks = chunk_code_file("owner/repo", "sha1", "src/api.ts", ts_code, "typescript")
    names = [(c.symbol_name, c.node_type, c.start_line, c.end_line) for c in chunks]
    assert ("User", "declaration", 3, 5) in names
    assert ("fetchUser", "arrow_function", 7, 9) in names
    assert chunks[0].imports == ["axios"]

    tsx_code = (
        "import React from 'react';\n"
        "export const Badge = ({ label }: { label: string }) => <span>{label}</span>;\n"
    )
    tsx_chunks = chunk_code_file("owner/repo", "sha1", "src/Badge.tsx", tsx_code, "tsx")
    assert len(tsx_chunks) == 1
    assert tsx_chunks[0].symbol_name == "Badge"
    assert tsx_chunks[0].node_type == "arrow_function"
    assert tsx_chunks[0].start_line == 2
    assert tsx_chunks[0].end_line == 2


def test_cpp_java_go_ast_chunking() -> None:
    cpp_code = (
        "#include <vector>\n"
        "struct Node {\n"
        "  int val;\n"
        "};\n"
        "int add(int a, int b) {\n"
        "  return a + b;\n"
        "}\n"
    )
    cpp_chunks = chunk_code_file("owner/repo", "sha1", "src/math.cpp", cpp_code, "cpp")
    assert [(c.symbol_name, c.node_type) for c in cpp_chunks] == [("Node", "struct"), ("add", "function")]
    assert cpp_chunks[0].imports == ["vector"]

    java_code = (
        "import java.util.List;\n"
        "public class UserController {\n"
        "  public String ping() {\n"
        '    return "pong";\n'
        "  }\n"
        "}\n"
    )
    java_chunks = chunk_code_file("owner/repo", "sha1", "UserController.java", java_code, "java")
    assert java_chunks[0].symbol_name == "UserController"
    assert java_chunks[0].node_type == "class"
    assert java_chunks[0].imports == ["java.util.List"]

    go_code = (
        'package main\n'
        'import "fmt"\n'
        "type Config struct {\n"
        "  Port int\n"
        "}\n"
        "func Start() {\n"
        '  fmt.Println("started")\n'
        "}\n"
    )
    go_chunks = chunk_code_file("owner/repo", "sha1", "main.go", go_code, "go")
    assert [(c.symbol_name, c.node_type) for c in go_chunks] == [("Config", "struct"), ("Start", "function")]
    assert go_chunks[0].imports == ["fmt"]


def test_large_function_splits_preserving_signature_and_docstring() -> None:
    body_lines = [f"    total += {i}" for i in range(180)]
    code = (
        "def massive_compute(items: list[int]) -> int:\n"
        '    """Compute a very long aggregation."""\n'
        "    total = 0\n"
        + "\n".join(body_lines)
        + "\n    return total\n"
    )
    chunks = chunk_code_file("owner/repo", "sha1", "src/big.py", code, "python", max_node_lines=150)
    assert len(chunks) == 2
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 150
    assert chunks[1].start_line == 151
    assert chunks[1].end_line == 184
    assert "def massive_compute(items: list[int]) -> int:" in chunks[1].text
    assert '"""Compute a very long aggregation."""' in chunks[1].text


def test_large_class_decomposes_into_methods() -> None:
    filler = "\n".join(["        x = 1" for _ in range(155)])
    code = (
        "class BigService:\n"
        "    def step_one(self) -> None:\n"
        f"{filler}\n"
        "    def step_two(self) -> int:\n"
        "        return 2\n"
    )
    chunks = chunk_code_file("owner/repo", "sha1", "src/service.py", code, "python", max_node_lines=150)
    assert any(c.symbol_name == "BigService.step_one" for c in chunks)
    assert any(c.symbol_name == "BigService.step_two" for c in chunks)


def test_markdown_and_config_chunking(tmp_path: Path) -> None:
    md_content = "# RepoLens\nIntro line\n## Architecture\nDetails here\n"
    md_chunks = chunk_markdown_file("owner/repo", "sha1", "README.md", md_content)
    assert len(md_chunks) == 2
    assert md_chunks[0].symbol_name == "RepoLens"
    assert md_chunks[0].file_type == "config"
    assert md_chunks[1].symbol_name == "Architecture"
    assert md_chunks[1].start_line == 3
    assert md_chunks[1].end_line == 4

    (tmp_path / "README.md").write_text(md_content, encoding="utf-8")
    (tmp_path / "package.json").write_text('{\n  "name": "repolens"\n}\n', encoding="utf-8")
    (tmp_path / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    all_chunks = chunk_repository_files(
        tmp_path,
        ["README.md", "package.json", "app.py"],
        repo_key="owner/repo",
        commit_sha="sha1",
    )
    assert len(all_chunks) == 4
    payload = all_chunks[-1].to_payload()
    assert payload["repo_key"] == "owner/repo"
    assert payload["commit_sha"] == "sha1"
    assert payload["file_type"] == "code"
    assert payload["language"] == "python"
    assert payload["start_line"] == 1
    assert payload["end_line"] == 2
