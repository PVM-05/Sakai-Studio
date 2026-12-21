# -*- coding: utf-8 -*-
"""AST Line-Range Indexer & Query Tool for Sakai Studio."""
from __future__ import annotations

import argparse
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
SRC_DIR = ROOT / "src"
INDEX_OUT = ROOT / ".agents" / "CODE_INDEX.md"


def extract_file_symbols(py_path: pathlib.Path):
    text = py_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    tree = ast.parse(text, filename=py_path.as_posix())
    items = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_l = getattr(node, "end_lineno", node.lineno)
            methods = []
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_end = getattr(sub, "end_lineno", sub.lineno)
                    methods.append((sub.name, sub.lineno, m_end))
            items.append(("class", node.name, node.lineno, end_l, methods))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_l = getattr(node, "end_lineno", node.lineno)
            items.append(("def", node.name, node.lineno, end_l, []))
    return len(lines), items


def build_index(min_lines: int = 400) -> str:
    py_files = []
    for p in sorted(SRC_DIR.rglob("*.py")):
        if "omnivoice/eval" in p.as_posix() or "omnivoice/scripts" in p.as_posix():
            continue
        line_cnt, symbols = extract_file_symbols(p)
        if line_cnt >= min_lines:
            py_files.append((line_cnt, p.relative_to(ROOT).as_posix(), symbols))

    py_files.sort(key=lambda x: x[0], reverse=True)
    out = [
        "# AST Code Index (Top Files >= 400 Lines)",
        "Use `StartLine`..`EndLine` with `read_file`. Refresh: `python .agents/skills/code-index/scripts/build_code_index.py`",
        "",
    ]
    for line_cnt, rel, symbols in py_files:
        out.append(f"## `{rel}` ({line_cnt}L)")
        for kind, name, s_line, e_line, methods in symbols:
            if kind == "class":
                out.append(f"- `class {name}` L{s_line}-{e_line}")
                for m_name, ms, me in methods:
                    out.append(f"  - `{m_name}` L{ms}-{me}")
            else:
                out.append(f"- `def {name}` L{s_line}-{e_line}")
        out.append("")
    content = "\n".join(out)
    INDEX_OUT.write_text(content, encoding="utf-8")
    return content


def query_symbols(q: str, source=None, limit=20) -> None:
    q_low = q.lower()
    hits = 0
    for p in ([source] if source else sorted(SRC_DIR.rglob("*.py"))):
        rel = p.relative_to(ROOT).as_posix()
        _, symbols = extract_file_symbols(p)
        for kind, name, s_line, e_line, methods in symbols:
            if q_low in name.lower():
                print(f"{rel}:{s_line}-{e_line}  {kind} {name}")
                hits += 1
                if hits >= limit:
                    return
            for m_name, ms, me in methods:
                if q_low in m_name.lower() or q_low in f"{name}.{m_name}".lower():
                    print(f"{rel}:{ms}-{me}  {name}.{m_name}")
                    hits += 1
                    if hits >= limit:
                        return
    if hits == 0:
        print("no matching symbols found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", "-q", type=str, default="", help="Query symbol substring")
    parser.add_argument("--min-lines", type=int, default=400)
    parser.add_argument("--file", type=pathlib.Path, help="Restrict query to one Python file under src")
    parser.add_argument("--limit", type=int, default=20, help="Maximum query results")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.file:
        args.file = (ROOT / args.file).resolve()
        if not args.query or not args.file.is_relative_to(SRC_DIR) or not args.file.is_file() or args.file.suffix != ".py":
            parser.error("--file requires --query and a Python source under src")
    if args.query:
        query_symbols(args.query, args.file, args.limit)
    else:
        content = build_index(min_lines=args.min_lines)
        print(f"Wrote {INDEX_OUT.as_posix()} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
