"""Phase 2 (Stage 3): Tree-sitter AST-aware chunking and contextual header generation."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from fastembed import SparseTextEmbedding
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models
import tree_sitter
import tree_sitter_cpp
import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript

from backend.config import Settings, get_settings
from backend.core.qdrant_client import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    ensure_repolens_collection,
    fetch_existing_point_ids,
    update_points_commit_sha,
    upsert_points_batch,
)

EXTENSION_TO_LANGUAGE: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".cpp": "cpp",
    ".c": "cpp",
    ".h": "cpp",
    ".java": "java",
    ".go": "go",
}

CONFIG_EXTENSION_TO_LANGUAGE: Dict[str, str] = {
    ".md": "markdown",
    ".json": "json",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
    ".rs": "rust",
}

IMPORT_NODE_TYPES = frozenset(
    {
        "import_statement",
        "import_from_statement",
        "import_declaration",
        "preproc_include",
        "package_clause",
        "package_declaration",
    }
)

TARGET_AST_NODE_TYPES: Dict[str, frozenset[str]] = {
    "python": frozenset({"function_definition", "class_definition", "decorated_definition"}),
    "javascript": frozenset(
        {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "lexical_declaration",
            "variable_declaration",
            "export_statement",
        }
    ),
    "typescript": frozenset(
        {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "lexical_declaration",
            "variable_declaration",
            "export_statement",
        }
    ),
    "tsx": frozenset(
        {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "lexical_declaration",
            "variable_declaration",
            "export_statement",
        }
    ),
    "cpp": frozenset(
        {
            "function_definition",
            "class_specifier",
            "struct_specifier",
            "namespace_definition",
            "declaration",
        }
    ),
    "java": frozenset(
        {
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "method_declaration",
            "constructor_declaration",
            "record_declaration",
        }
    ),
    "go": frozenset(
        {
            "function_declaration",
            "method_declaration",
            "type_declaration",
        }
    ),
}

CLASS_CONTAINER_TYPES = frozenset(
    {"class_definition", "class_declaration", "class_specifier", "struct_specifier", "interface_declaration"}
)
METHOD_NODE_TYPES = frozenset({"function_definition", "method_definition", "method_declaration", "constructor_declaration"})


@dataclass(frozen=True)
class CodeChunk:
    """Structured code or config chunk with line-accurate metadata and contextual header."""

    repo_key: str
    commit_sha: str
    file_path: str
    symbol_name: str
    node_type: str
    file_type: str  # "code" or "config"
    language: str
    start_line: int
    end_line: int
    imports: List[str] = field(default_factory=list)
    raw_code: str = ""
    text: str = ""
    content_hash: str = ""

    def to_payload(self) -> Dict[str, object]:
        """Serialize chunk into Qdrant point payload format specified in SPEC.md."""
        return {
            "repo_key": self.repo_key,
            "commit_sha": self.commit_sha,
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "node_type": self.node_type,
            "file_type": self.file_type,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "language": self.language,
            "imports": self.imports,
            "content_hash": self.content_hash,
            "text": self.text,
        }


@lru_cache(maxsize=16)
def get_ts_language(language: str) -> tree_sitter.Language:
    """Load and cache the Tree-sitter Language object for a supported language."""
    mapping = {
        "python": tree_sitter_python.language,
        "javascript": tree_sitter_javascript.language,
        "typescript": tree_sitter_typescript.language_typescript,
        "tsx": tree_sitter_typescript.language_tsx,
        "cpp": tree_sitter_cpp.language,
        "java": tree_sitter_java.language,
        "go": tree_sitter_go.language,
    }
    if language not in mapping:
        raise ValueError(f"Unsupported Tree-sitter language: {language}")
    return tree_sitter.Language(mapping[language]())


def build_contextual_header(
    file_path: str,
    scope: str,
    imports: Sequence[str],
    start_line: int,
    end_line: int,
    raw_code: str,
) -> str:
    """Prepend contextual metadata header before raw code per SPEC.md."""
    imports_str = ", ".join(imports[:15]) if imports else "none"
    return (
        f"File: {file_path}\n"
        f"Scope: {scope}\n"
        f"Imports: {imports_str}\n"
        f"Lines: {start_line}-{end_line}\n"
        f"---\n"
        f"{raw_code}"
    )


def compute_content_hash(raw_code: str, file_path: str, symbol_name: str) -> str:
    """Compute deterministic SHA-256 hash for chunk deduplication."""
    digest_input = f"{file_path}\n{symbol_name}\n{raw_code}".encode("utf-8", errors="ignore")
    return hashlib.sha256(digest_input).hexdigest()


def _node_text(node: tree_sitter.Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_imports(root: tree_sitter.Node, source_bytes: bytes, language: str) -> List[str]:
    """Extract imported module/package names from top-level AST nodes."""
    imports: List[str] = []
    seen = set()

    def _add(item: str) -> None:
        cleaned = item.strip().strip("'\"<>")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            imports.append(cleaned)

    for child in root.children:
        if child.type not in IMPORT_NODE_TYPES:
            continue
        text = _node_text(child, source_bytes)
        if language == "python":
            if child.type == "import_from_statement":
                mod_node = child.child_by_field_name("module_name")
                if mod_node is not None:
                    mod_text = _node_text(mod_node, source_bytes)
                    # If relative import is bare dots (e.g. `from . import foo`), include imported names
                    if set(mod_text) == {"."}:
                        added_any = False
                        for sub in child.children:
                            if sub is not mod_node and sub.type in {"dotted_name", "aliased_import"}:
                                sub_name = _node_text(sub, source_bytes).split(" as ")[0]
                                _add(f"{mod_text}{sub_name}")
                                added_any = True
                        if not added_any:
                            _add(mod_text)
                    else:
                        _add(mod_text)
            else:
                for sub in child.children:
                    if sub.type in {"dotted_name", "aliased_import"}:
                        _add(_node_text(sub, source_bytes).split(" as ")[0])
        elif language in {"javascript", "typescript", "tsx"}:
            match = re.search(r"""from\s+['"]([^'"]+)['"]|import\s+['"]([^'"]+)['"]""", text)
            if match:
                _add(match.group(1) or match.group(2) or "")
        elif language == "cpp":
            match = re.search(r"""#include\s+[<"]([^>"]+)[>"]""", text)
            if match:
                _add(match.group(1))
        elif language == "java":
            if child.type == "import_declaration":
                _add(text.replace("import", "").replace("static", "").replace(";", ""))
        elif language == "go":
            for match in re.findall(r'"([^"]+)"', text):
                _add(match)

    return imports


def _find_descendant_by_type(node: tree_sitter.Node, types: frozenset[str]) -> Optional[tree_sitter.Node]:
    for child in node.children:
        if child.type in types:
            return child
        found = _find_descendant_by_type(child, types)
        if found is not None:
            return found
    return None


def _extract_symbol_name(node: tree_sitter.Node, source_bytes: bytes) -> str:
    """Extract a clean symbol identifier from an AST node."""
    # Unwrap decorated_definition or export_statement to inner declaration.
    target = node
    if target.type == "decorated_definition":
        inner = target.child_by_field_name("definition")
        if inner is not None:
            target = inner
    elif target.type == "export_statement":
        decl = target.child_by_field_name("declaration")
        if decl is not None:
            target = decl

    name_node = target.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source_bytes)

    if target.type in {"lexical_declaration", "variable_declaration"}:
        declarator = _find_descendant_by_type(target, frozenset({"variable_declarator"}))
        if declarator is not None:
            var_name = declarator.child_by_field_name("name")
            if var_name is not None:
                return _node_text(var_name, source_bytes)

    if target.type == "function_definition":
        declarator = target.child_by_field_name("declarator")
        if declarator is not None:
            ident = _find_descendant_by_type(declarator, frozenset({"identifier", "field_identifier", "qualified_identifier"}))
            if ident is not None:
                return _node_text(ident, source_bytes)

    if target.type == "type_declaration":
        spec = _find_descendant_by_type(target, frozenset({"type_spec"}))
        if spec is not None:
            spec_name = spec.child_by_field_name("name")
            if spec_name is not None:
                return _node_text(spec_name, source_bytes)

    return "<anonymous>"


def _classify_node_type(node: tree_sitter.Node, source_bytes: bytes) -> Optional[str]:
    """Classify AST node into semantic node_type, or None if not a target unit."""
    ntype = node.type
    if ntype == "decorated_definition":
        inner = node.child_by_field_name("definition")
        return _classify_node_type(inner, source_bytes) if inner is not None else None
    if ntype == "export_statement":
        decl = node.child_by_field_name("declaration")
        if decl is None:
            return None
        return _classify_node_type(decl, source_bytes)
    if ntype in {"lexical_declaration", "variable_declaration"}:
        if _find_descendant_by_type(node, frozenset({"arrow_function"})) is not None:
            return "arrow_function"
        if _find_descendant_by_type(node, frozenset({"function_expression"})) is not None:
            return "function"
        return None
    if ntype in {"function_definition", "function_declaration"}:
        return "function"
    if ntype in {"method_definition", "method_declaration", "constructor_declaration"}:
        return "method"
    if ntype in {"class_definition", "class_declaration", "class_specifier", "record_declaration"}:
        return "class"
    if ntype in {"struct_specifier", "type_declaration"}:
        return "struct"
    if ntype in {"interface_declaration", "type_alias_declaration", "enum_declaration", "namespace_definition"}:
        return "declaration"
    if ntype == "declaration":
        # In C++, only keep top-level declarations that declare functions/structs/classes
        text = _node_text(node, source_bytes)
        if "(" in text or "struct " in text or "class " in text:
            return "declaration"
        return None
    return None


def _node_line_span(node: tree_sitter.Node, total_lines: int) -> Tuple[int, int]:
    """Convert Tree-sitter 0-based Points to 1-based inclusive (start_line, end_line)."""
    start_line = node.start_point.row + 1
    end_row = node.end_point.row
    if node.end_point.column == 0 and end_row > node.start_point.row:
        end_row -= 1
    end_line = min(max(end_row + 1, start_line), total_lines)
    return start_line, end_line


def _extract_signature_and_docstring(
    lines: List[str],
    start_line: int,
    end_line: int,
    language: str,
) -> str:
    """Extract the signature line(s) and optional leading docstring for large-node splits."""
    slice_lines = lines[start_line - 1 : min(end_line, start_line + 14)]
    header_lines: List[str] = []
    in_docstring = False
    quote_delim = ""

    for idx, line in enumerate(slice_lines):
        stripped = line.strip()
        if idx == 0:
            header_lines.append(line)
            if language == "python":
                continue
            if stripped.endswith("{") or stripped.endswith(":"):
                continue
        else:
            if not in_docstring and language == "python" and (stripped.startswith('"""') or stripped.startswith("'''")):
                quote_delim = stripped[:3]
                header_lines.append(line)
                if stripped.count(quote_delim) == 1:
                    in_docstring = True
                    continue
                break
            if in_docstring:
                header_lines.append(line)
                if quote_delim in stripped:
                    break
                continue
            if len(header_lines) < 3 and (stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*")):
                header_lines.append(line)
                continue
            break

    return "\n".join(header_lines)


def _split_large_node(
    repo_key: str,
    commit_sha: str,
    file_path: str,
    symbol_name: str,
    node_type: str,
    language: str,
    imports: List[str],
    lines: List[str],
    start_line: int,
    end_line: int,
    max_lines: int,
) -> List[CodeChunk]:
    """Split a node exceeding max_lines into sub-chunks while preserving signature/docstring."""
    total_node_lines = end_line - start_line + 1
    if total_node_lines <= max_lines:
        raw_code = "\n".join(lines[start_line - 1 : end_line])
        text = build_contextual_header(file_path, symbol_name, imports, start_line, end_line, raw_code)
        return [
            CodeChunk(
                repo_key=repo_key,
                commit_sha=commit_sha,
                file_path=file_path,
                symbol_name=symbol_name,
                node_type=node_type,
                file_type="code",
                language=language,
                start_line=start_line,
                end_line=end_line,
                imports=imports,
                raw_code=raw_code,
                text=text,
                content_hash=compute_content_hash(raw_code, file_path, symbol_name),
            )
        ]

    sig_context = _extract_signature_and_docstring(lines, start_line, end_line, language)
    chunks: List[CodeChunk] = []
    cursor = start_line
    part = 1
    while cursor <= end_line:
        chunk_end = min(cursor + max_lines - 1, end_line)
        body_slice = "\n".join(lines[cursor - 1 : chunk_end])
        if cursor == start_line:
            combined_code = body_slice
        else:
            combined_code = f"{sig_context}\n# ... (continued lines {cursor}-{chunk_end})\n{body_slice}"

        scope = f"{symbol_name} (part {part})"
        text = build_contextual_header(file_path, scope, imports, cursor, chunk_end, combined_code)
        chunks.append(
            CodeChunk(
                repo_key=repo_key,
                commit_sha=commit_sha,
                file_path=file_path,
                symbol_name=symbol_name,
                node_type=node_type,
                file_type="code",
                language=language,
                start_line=cursor,
                end_line=chunk_end,
                imports=imports,
                raw_code=body_slice,
                text=text,
                content_hash=compute_content_hash(combined_code, file_path, scope),
            )
        )
        cursor = chunk_end + 1
        part += 1

    return chunks


def _extract_class_body_methods(
    class_node: tree_sitter.Node,
    class_name: str,
    source_bytes: bytes,
    lines: List[str],
    repo_key: str,
    commit_sha: str,
    file_path: str,
    language: str,
    imports: List[str],
    max_lines: int,
) -> List[CodeChunk]:
    """For oversized classes, extract individual methods with Class.method scope."""
    body = class_node.child_by_field_name("body") or class_node
    method_chunks: List[CodeChunk] = []
    total_lines = len(lines)

    for child in body.children:
        target = child
        if target.type == "decorated_definition":
            inner = target.child_by_field_name("definition")
            if inner is None or inner.type not in METHOD_NODE_TYPES:
                continue
        elif target.type not in METHOD_NODE_TYPES:
            continue

        method_name = _extract_symbol_name(child, source_bytes)
        scoped_name = f"{class_name}.{method_name}"
        m_start, m_end = _node_line_span(child, total_lines)
        method_chunks.extend(
            _split_large_node(
                repo_key=repo_key,
                commit_sha=commit_sha,
                file_path=file_path,
                symbol_name=scoped_name,
                node_type="method",
                language=language,
                imports=imports,
                lines=lines,
                start_line=m_start,
                end_line=m_end,
                max_lines=max_lines,
            )
        )

    return method_chunks


def chunk_code_file(
    repo_key: str,
    commit_sha: str,
    file_path: str,
    content: str,
    language: str,
    max_node_lines: int = 150,
) -> List[CodeChunk]:
    """Parse a source code file with Tree-sitter and extract AST-aware chunks."""
    lines = content.splitlines()
    if not lines:
        return []

    source_bytes = content.encode("utf-8", errors="replace")
    parser = tree_sitter.Parser(get_ts_language(language))
    tree = parser.parse(source_bytes)
    root = tree.root_node

    imports = _extract_imports(root, source_bytes, language)
    target_types = TARGET_AST_NODE_TYPES.get(language, frozenset())
    chunks: List[CodeChunk] = []
    total_lines = len(lines)

    for child in root.children:
        if child.type not in target_types:
            continue
        node_type = _classify_node_type(child, source_bytes)
        if node_type is None:
            continue

        symbol_name = _extract_symbol_name(child, source_bytes)
        start_line, end_line = _node_line_span(child, total_lines)

        # If a class exceeds max_node_lines, decompose into its methods when possible.
        inner = child.child_by_field_name("definition") if child.type == "decorated_definition" else child
        if inner is None:
            inner = child
        if inner.type == "export_statement" and inner.child_by_field_name("declaration") is not None:
            inner = inner.child_by_field_name("declaration")  # type: ignore[assignment]

        if (end_line - start_line + 1) > max_node_lines and inner.type in CLASS_CONTAINER_TYPES:
            method_chunks = _extract_class_body_methods(
                class_node=inner,
                class_name=symbol_name,
                source_bytes=source_bytes,
                lines=lines,
                repo_key=repo_key,
                commit_sha=commit_sha,
                file_path=file_path,
                language=language,
                imports=imports,
                max_lines=max_node_lines,
            )
            if method_chunks:
                chunks.extend(method_chunks)
                continue

        chunks.extend(
            _split_large_node(
                repo_key=repo_key,
                commit_sha=commit_sha,
                file_path=file_path,
                symbol_name=symbol_name,
                node_type=node_type,
                language=language,
                imports=imports,
                lines=lines,
                start_line=start_line,
                end_line=end_line,
                max_lines=max_node_lines,
            )
        )

    # Fallback for scripts or files with only top-level statements (no functions/classes).
    if not chunks:
        return chunk_line_based(
            repo_key=repo_key,
            commit_sha=commit_sha,
            file_path=file_path,
            content=content,
            language=language,
            file_type="code",
            node_type="module",
            imports=imports,
            max_lines=max_node_lines,
        )

    return chunks


def chunk_markdown_file(
    repo_key: str,
    commit_sha: str,
    file_path: str,
    content: str,
    max_lines: int = 120,
) -> List[CodeChunk]:
    """Header-aware splitter for Markdown documentation files."""
    lines = content.splitlines()
    if not lines:
        return []

    sections: List[Tuple[str, int, int]] = []
    current_title = "Introduction"
    section_start = 1

    for idx, line in enumerate(lines, start=1):
        heading_match = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if heading_match and idx > section_start:
            sections.append((current_title, section_start, idx - 1))
            current_title = heading_match.group(2)
            section_start = idx
        elif heading_match and idx == 1:
            current_title = heading_match.group(2)

    sections.append((current_title, section_start, len(lines)))

    chunks: List[CodeChunk] = []
    for title, sec_start, sec_end in sections:
        cursor = sec_start
        while cursor <= sec_end:
            chunk_end = min(cursor + max_lines - 1, sec_end)
            raw_code = "\n".join(lines[cursor - 1 : chunk_end])
            if raw_code.strip():
                text = build_contextual_header(file_path, title, [], cursor, chunk_end, raw_code)
                chunks.append(
                    CodeChunk(
                        repo_key=repo_key,
                        commit_sha=commit_sha,
                        file_path=file_path,
                        symbol_name=title,
                        node_type="section",
                        file_type="config",
                        language="markdown",
                        start_line=cursor,
                        end_line=chunk_end,
                        imports=[],
                        raw_code=raw_code,
                        text=text,
                        content_hash=compute_content_hash(raw_code, file_path, title),
                    )
                )
            cursor = chunk_end + 1

    return chunks


def chunk_line_based(
    repo_key: str,
    commit_sha: str,
    file_path: str,
    content: str,
    language: str,
    file_type: str = "config",
    node_type: str = "config",
    imports: Optional[List[str]] = None,
    max_lines: int = 120,
) -> List[CodeChunk]:
    """Line-based splitter for config files and non-AST files."""
    lines = content.splitlines()
    if not lines:
        return []

    imp_list = imports or []
    chunks: List[CodeChunk] = []
    cursor = 1
    part = 1
    while cursor <= len(lines):
        chunk_end = min(cursor + max_lines - 1, len(lines))
        raw_code = "\n".join(lines[cursor - 1 : chunk_end])
        if raw_code.strip():
            scope = Path(file_path).name if part == 1 and chunk_end == len(lines) else f"{Path(file_path).name} (part {part})"
            text = build_contextual_header(file_path, scope, imp_list, cursor, chunk_end, raw_code)
            chunks.append(
                CodeChunk(
                    repo_key=repo_key,
                    commit_sha=commit_sha,
                    file_path=file_path,
                    symbol_name=scope,
                    node_type=node_type,
                    file_type=file_type,
                    language=language,
                    start_line=cursor,
                    end_line=chunk_end,
                    imports=imp_list,
                    raw_code=raw_code,
                    text=text,
                    content_hash=compute_content_hash(raw_code, file_path, scope),
                )
            )
        cursor = chunk_end + 1
        part += 1

    return chunks


def chunk_repository_files(
    repo_dir: Path,
    valid_files: Sequence[str],
    repo_key: str,
    commit_sha: str,
    settings: Optional[Settings] = None,
) -> List[CodeChunk]:
    """Chunk all filtered repository files using AST-aware or header/line splitters."""
    cfg = settings or get_settings()
    all_chunks: List[CodeChunk] = []

    for rel_path in valid_files:
        file_path = repo_dir / rel_path
        if not file_path.is_file():
            continue
        content = file_path.read_text(encoding="utf-8", errors="replace")
        if not content.strip():
            continue

        ext = file_path.suffix.lower()
        if ext in EXTENSION_TO_LANGUAGE:
            lang = EXTENSION_TO_LANGUAGE[ext]
            all_chunks.extend(
                chunk_code_file(
                    repo_key=repo_key,
                    commit_sha=commit_sha,
                    file_path=rel_path,
                    content=content,
                    language=lang,
                    max_node_lines=cfg.max_ast_node_lines,
                )
            )
        elif ext == ".md":
            all_chunks.extend(
                chunk_markdown_file(
                    repo_key=repo_key,
                    commit_sha=commit_sha,
                    file_path=rel_path,
                    content=content,
                )
            )
        else:
            lang = CONFIG_EXTENSION_TO_LANGUAGE.get(ext, "text")
            all_chunks.extend(
                chunk_line_based(
                    repo_key=repo_key,
                    commit_sha=commit_sha,
                    file_path=rel_path,
                    content=content,
                    language=lang,
                    file_type="config",
                )
            )

    return all_chunks


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or dimensions mismatch."""


@dataclass(frozen=True)
class IndexingStats:
    """Summary of Stage 4 chunk embedding and Qdrant upsert execution."""

    total_chunks: int
    embedded_chunks: int
    reused_chunks: int
    batches_processed: int


def compute_point_id(repo_key: str, file_path: str, start_line: int, content_hash: str) -> str:
    """Derive a deterministic UUIDv5 point ID from sha256(repo_key:file_path:start_line:content_hash)."""
    raw = f"{repo_key}:{file_path}:{start_line}:{content_hash}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, digest))


def iter_batches(items: Sequence[CodeChunk], batch_size: int) -> Iterable[Sequence[CodeChunk]]:
    """Yield slices of items bounded by batch_size."""
    step = max(1, batch_size)
    for idx in range(0, len(items), step):
        yield items[idx : idx + step]


def estimate_tokens(text: str) -> int:
    """Roughly estimate token count (~4 chars/token) for rate-limit batch budgeting."""
    return max(1, len(text or "") // 4)


def iter_token_aware_batches(
    items: Sequence[Tuple[str, CodeChunk]],
    max_items: int,
    max_tokens: int = 12000,
) -> List[List[Tuple[str, CodeChunk]]]:
    """Split (point_id, chunk) pairs into batches bounded by both item count and token budget."""
    batches: List[List[Tuple[str, CodeChunk]]] = []
    current_batch: List[Tuple[str, CodeChunk]] = []
    current_tokens = 0
    item_cap = max(1, max_items)
    token_cap = max(500, max_tokens)

    for pair in items:
        est = estimate_tokens(pair[1].text)
        if current_batch and (len(current_batch) >= item_cap or (current_tokens + est) > token_cap):
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        current_batch.append(pair)
        current_tokens += est

    if current_batch:
        batches.append(current_batch)
    return batches


def _is_rate_limit_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        marker in text
        for marker in ("429", "resource_exhausted", "rate limit", "ratelimit", "too many requests", "quota")
    )


def extract_retry_delay_seconds(exc: Exception, default_seconds: float = 20.0) -> float:
    """Extract retryDelay seconds from Gemini/OpenAI 429 error text and add a +2s safety buffer."""
    raw = str(exc)
    patterns = (
        r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s?",
        r"retry\s+in\s+(\d+(?:\.\d+)?)s",
        r"retry_after['\"]?\s*[:=]\s*(\d+(?:\.\d+)?)",
    )
    parsed_delay: Optional[float] = None
    for pat in patterns:
        match = re.search(pat, raw, re.IGNORECASE)
        if match:
            try:
                parsed_delay = float(match.group(1))
                break
            except ValueError:
                pass
    base = parsed_delay if parsed_delay is not None else default_seconds
    return min(max(base + 2.0, 2.0), 120.0)


async def _emit_callback(
    cb: Optional[Callable[..., Any]],
    *args: Any,
) -> None:
    if cb is None:
        return
    res = cb(*args)
    if inspect.isawaitable(res):
        await res


class DenseEmbedder:
    """Configurable dense embedder supporting OpenAI and Gemini embedding models."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    async def _embed_once(self, texts: List[str]) -> List[List[float]]:
        provider = self.settings.embedding_provider
        expected_dim = self.settings.EMBEDDING_DIM

        if provider == "openai":
            if not self.settings.openai_api_key:
                raise EmbeddingError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER='openai'.")
            client = AsyncOpenAI(api_key=self.settings.openai_api_key)
            kwargs: Dict[str, object] = {
                "model": self.settings.embedding_model,
                "input": texts,
            }
            if "text-embedding-3" in self.settings.embedding_model:
                kwargs["dimensions"] = expected_dim
            resp = await client.embeddings.create(**kwargs)  # type: ignore[arg-type]
            vectors = [list(item.embedding) for item in resp.data]
        elif provider == "gemini":
            if not self.settings.gemini_api_key:
                raise EmbeddingError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER='gemini'.")
            client = genai.Client(api_key=self.settings.gemini_api_key)

            def _call_gemini() -> List[List[float]]:
                result = client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=texts,
                    config=genai_types.EmbedContentConfig(output_dimensionality=expected_dim),
                )
                return [list(emb.values) for emb in (result.embeddings or [])]

            vectors = await asyncio.to_thread(_call_gemini)
        else:
            raise EmbeddingError(f"Unsupported embedding provider: {provider}")

        if len(vectors) != len(texts):
            raise EmbeddingError(f"Expected {len(texts)} embeddings, received {len(vectors)}.")
        for vec in vectors:
            if len(vec) != expected_dim:
                raise EmbeddingError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)}."
                )
        return vectors

    async def embed_batch(
        self,
        texts: List[str],
        on_retry_wait: Optional[Callable[[float, int, int], Any]] = None,
        max_retries: int = 5,
    ) -> List[List[float]]:
        """Generate dense embedding vectors with automatic 429 retryDelay backoff."""
        if not texts:
            return []

        for attempt in range(max_retries + 1):
            try:
                return await self._embed_once(texts)
            except EmbeddingError:
                raise
            except Exception as exc:
                if attempt < max_retries and _is_rate_limit_error(exc):
                    wait_seconds = extract_retry_delay_seconds(exc, default_seconds=20.0)
                    await _emit_callback(on_retry_wait, wait_seconds, attempt + 1, max_retries)
                    await asyncio.sleep(wait_seconds)
                    continue
                raise EmbeddingError(f"Dense embedding failed: {exc}") from exc

        raise EmbeddingError("Dense embedding failed after maximum retries.")


class SparseBM25Embedder:
    """Local BM25 sparse vector embedder powered by fastembed (Qdrant/bm25)."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._model: Optional[SparseTextEmbedding] = None

    def _get_model(self) -> SparseTextEmbedding:
        if self._model is None:
            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    async def embed_batch(self, texts: List[str]) -> List[models.SparseVector]:
        """Generate sparse BM25 vectors for a batch of texts."""
        if not texts:
            return []

        def _encode() -> List[models.SparseVector]:
            model = self._get_model()
            results = list(model.embed(texts))
            return [
                models.SparseVector(
                    indices=[int(i) for i in item.indices],
                    values=[float(v) for v in item.values],
                )
                for item in results
            ]

        return await asyncio.to_thread(_encode)


async def index_chunks_to_qdrant(
    qdrant_client: AsyncQdrantClient,
    chunks: Sequence[CodeChunk],
    repo_key: str,
    commit_sha: str,
    settings: Optional[Settings] = None,
    dense_embedder: Optional[DenseEmbedder] = None,
    sparse_embedder: Optional[SparseBM25Embedder] = None,
    on_progress: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
) -> IndexingStats:
    """Ensure collection schema, reuse unchanged hashes, token-aware batch-embed, and upsert into Qdrant."""
    cfg = settings or get_settings()
    if not chunks:
        return IndexingStats(total_chunks=0, embedded_chunks=0, reused_chunks=0, batches_processed=0)

    await ensure_repolens_collection(qdrant_client, cfg)
    existing_ids = await fetch_existing_point_ids(qdrant_client, cfg.qdrant_collection_name, repo_key)

    reused_ids: List[str] = []
    to_embed: List[Tuple[str, CodeChunk]] = []
    seen_batch_ids = set()

    for chunk in chunks:
        point_id = compute_point_id(repo_key, chunk.file_path, chunk.start_line, chunk.content_hash)
        if point_id in seen_batch_ids:
            continue
        seen_batch_ids.add(point_id)
        if point_id in existing_ids:
            reused_ids.append(point_id)
        else:
            to_embed.append((point_id, chunk))

    if reused_ids:
        await update_points_commit_sha(qdrant_client, cfg.qdrant_collection_name, reused_ids, commit_sha)

    d_embedder = dense_embedder or DenseEmbedder(cfg)
    s_embedder = sparse_embedder or SparseBM25Embedder(cfg.sparse_embedding_model)
    batch_size = min(max(cfg.embedding_batch_size, 50), 100) if len(to_embed) >= 50 else max(1, cfg.embedding_batch_size)
    batches = iter_token_aware_batches(
        to_embed,
        max_items=batch_size,
        max_tokens=cfg.embedding_batch_max_tokens,
    )

    supports_retry_cb = "on_retry_wait" in inspect.signature(d_embedder.embed_batch).parameters
    total_batches = len(batches)
    embedded_so_far = 0
    batches_processed = 0

    for batch_num, batch_pairs in enumerate(batches, start=1):
        texts = [pair[1].text for pair in batch_pairs]
        await _emit_callback(
            on_progress,
            "embedding",
            {
                "message": f"Embedding batch {batch_num}/{total_batches} ({embedded_so_far}/{len(to_embed)} chunks)...",
                "batch": batch_num,
                "total_batches": total_batches,
            },
        )

        async def _on_retry_wait(wait_s: float, attempt: int, max_retries: int) -> None:
            secs = max(1, int(round(wait_s)))
            await _emit_callback(
                on_progress,
                "embedding",
                {
                    "message": f"Rate limit reached — retrying in {secs}s (attempt {attempt}/{max_retries})...",
                    "rate_limited": True,
                    "retry_in_seconds": secs,
                },
            )

        dense_coro = (
            d_embedder.embed_batch(texts, on_retry_wait=_on_retry_wait)
            if supports_retry_cb
            else d_embedder.embed_batch(texts)
        )
        dense_vectors, sparse_vectors = await asyncio.gather(
            dense_coro,
            s_embedder.embed_batch(texts),
        )

        points: List[models.PointStruct] = []
        for (point_id, chunk), d_vec, s_vec in zip(batch_pairs, dense_vectors, sparse_vectors):
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: d_vec,
                        SPARSE_VECTOR_NAME: s_vec,
                    },
                    payload=chunk.to_payload(),
                )
            )

        await _emit_callback(
            on_progress,
            "indexing",
            {"message": f"Upserting batch {batch_num}/{total_batches} into Qdrant..."},
        )
        await upsert_points_batch(qdrant_client, cfg.qdrant_collection_name, points)
        embedded_so_far += len(batch_pairs)
        batches_processed += 1

        # Gentle inter-batch pause on live multi-batch runs to avoid hitting 30k TPM
        if (
            dense_embedder is None
            and batch_num < total_batches
            and cfg.embedding_inter_batch_delay_seconds > 0
        ):
            await asyncio.sleep(cfg.embedding_inter_batch_delay_seconds)

    return IndexingStats(
        total_chunks=len(chunks),
        embedded_chunks=len(to_embed),
        reused_chunks=len(reused_ids),
        batches_processed=batches_processed,
    )
