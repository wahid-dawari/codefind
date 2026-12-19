"""Extract functions and methods from Python source with the `ast` module."""

import ast
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {"node_modules", "site-packages", "venv", "env", "build", "dist", "__pycache__"}
MAX_FILE_BYTES = 1_000_000


@dataclass(frozen=True)
class Function:
    path: str
    name: str  # qualified, e.g. "Session.get"
    start: int
    end: int
    signature: str
    doc: str
    body: str  # source with the docstring removed


def parse_source(source: str, path: str) -> list[Function]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    # Split only on real newlines so that line numbers match ast's.
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    found: list[Function] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                found.append(_function(child, prefix, lines, path))
                visit(child, f"{prefix}{child.name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return found


def _function(node, prefix: str, lines: list[str], path: str) -> Function:
    doc = ast.get_docstring(node) or ""
    body = lines[node.lineno - 1 : node.end_lineno]
    if doc:
        expr = node.body[0]
        first, last = expr.lineno - node.lineno, expr.end_lineno - node.lineno
        body = body[:first] + body[last + 1 :]
    return Function(
        path=path, name=prefix + node.name, start=node.lineno, end=node.end_lineno,
        signature=f"{node.name}({ast.unparse(node.args)})", doc=doc, body="\n".join(body),
    )


def parse_repo(root: str | Path) -> Iterator[Function]:
    root = Path(root)
    for file in sorted(root.rglob("*.py")):
        relative = file.relative_to(root)
        if any(p in SKIP_DIRS or p.startswith(".") for p in relative.parts[:-1]):
            continue
        try:
            if file.stat().st_size <= MAX_FILE_BYTES:
                yield from parse_source(file.read_text("utf-8-sig"), relative.as_posix())
        except (SyntaxError, ValueError, RecursionError, OSError):
            continue  # unreadable or not valid Python for this interpreter
