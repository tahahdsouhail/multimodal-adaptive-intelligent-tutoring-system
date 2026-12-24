"""
tools_6_1.py

External tool/action layer for Zeus AI 6.1.

Tools included:
- CalculatorTool: safe numeric expressions
- PythonSandboxTool: sandboxed python exec (no imports, no filesystem, no network)
- LocalTextSearchTool: search over local text files (e.g. KG exports, notes)
- CurriculumEditorTool: safe edits on a JSON curriculum (add/update concepts)
- MemoryTool: read episodic facts / episodes (hooks into Hippocampus61)

Design:
- Tools are pure python and offline-safe by default.
- Each tool returns a ToolResult with: ok, output_text, data, error
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------- Common result -----------------------------

@dataclass
class ToolResult:
    ok: bool
    output_text: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class Tool:
    name: str = "tool"
    description: str = ""

    def run(self, **kwargs) -> ToolResult:
        raise NotImplementedError


# ----------------------------- Calculator -----------------------------

_ALLOWED_CALC_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Load,
    ast.Constant,
    ast.Call,
    ast.Name,
)

_ALLOWED_CALC_FUNCS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "pi": math.pi,
    "e": math.e,
}


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate a safe math expression (supports +,-,*,/,**,sqrt,log,sin,cos,tan,abs,round,pi,e)."

    def run(self, expression: str) -> ToolResult:
        expr = (expression or "").strip()
        if not expr:
            return ToolResult(ok=False, output_text="", error="Empty expression")

        try:
            tree = ast.parse(expr, mode="eval")
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"Parse error: {exc}")

        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_CALC_NODES):
                return ToolResult(ok=False, output_text="", error=f"Disallowed syntax: {type(node).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_CALC_FUNCS:
                    return ToolResult(ok=False, output_text="", error="Disallowed function call")
            if isinstance(node, ast.Name):
                if node.id not in _ALLOWED_CALC_FUNCS:
                    return ToolResult(ok=False, output_text="", error=f"Unknown name: {node.id}")

        try:
            val = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, dict(_ALLOWED_CALC_FUNCS))
            return ToolResult(ok=True, output_text=str(val), data={"value": val})
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"Eval error: {exc}")


# ----------------------------- Python Sandbox -----------------------------

class _NoImportBuiltins(dict):
    pass


_SAFE_BUILTINS = {
    "len": len,
    "range": range,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "print": print,
}


class PythonSandboxTool(Tool):
    """
    Sandboxed python evaluator.
    - No imports
    - No attribute access to dangerous objects
    - No filesystem/network
    - Executes code with very restricted builtins

    Supports returning the value of a final expression if user ends with:
        result = <expr>
    or:
        <expr>  (last expression auto-captured if possible)
    """
    name = "python_sandbox"
    description = "Run sandboxed Python (no imports, no filesystem, no network)."

    _DISALLOWED_PATTERNS = [
        r"__import__",
        r"import\s+",
        r"open\s*\(",
        r"os\.",
        r"sys\.",
        r"subprocess\.",
        r"socket\.",
        r"requests\.",
        r"urllib\.",
        r"pathlib\.",
        r"eval\s*\(",
        r"exec\s*\(",
        r"compile\s*\(",
        r"globals\s*\(",
        r"locals\s*\(",
        r"getattr\s*\(",
        r"setattr\s*\(",
        r"delattr\s*\(",
    ]

    def run(self, code: str, max_chars: int = 5000) -> ToolResult:
        src = (code or "").strip()
        if not src:
            return ToolResult(ok=False, output_text="", error="Empty code")

        for pat in self._DISALLOWED_PATTERNS:
            if re.search(pat, src):
                return ToolResult(ok=False, output_text="", error=f"Disallowed code pattern: {pat}")

        # parse AST to block attribute access and dunder usage
        try:
            tree = ast.parse(src, mode="exec")
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"Parse error: {exc}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                return ToolResult(ok=False, output_text="", error="Attribute access is disallowed in sandbox.")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                return ToolResult(ok=False, output_text="", error="Dunder names are disallowed.")

        env: Dict[str, Any] = {}
        builtins = _NoImportBuiltins(_SAFE_BUILTINS)

        # capture prints
        out_lines: List[str] = []

        def _cap_print(*args, **kwargs):
            sep = kwargs.get("sep", " ")
            line = sep.join(str(a) for a in args)
            out_lines.append(line)

        builtins["print"] = _cap_print

        try:
            exec(compile(tree, "<sandbox>", "exec"), {"__builtins__": builtins}, env)
        except Exception as exc:
            return ToolResult(ok=False, output_text="\n".join(out_lines)[-max_chars:], error=f"Runtime error: {exc}")

        # if user set result, return it
        if "result" in env:
            try:
                res = env["result"]
                out_lines.append(f"result = {res}")
            except Exception:
                pass

        out = "\n".join(out_lines).strip()
        return ToolResult(ok=True, output_text=out[:max_chars], data={"locals": {k: str(v) for k, v in env.items() if k != "__builtins__"}})


# ----------------------------- Local Text Search -----------------------------

class LocalTextSearchTool(Tool):
    name = "local_search"
    description = "Search local text files for a query and return best matching snippets."

    def run(self, query: str, base_dir: str = ".", glob_pattern: str = r".*\.(txt|md|json|jsonl)$", max_hits: int = 5) -> ToolResult:
        q = (query or "").strip()
        if not q:
            return ToolResult(ok=False, output_text="", error="Empty query")

        try:
            rx = re.compile(glob_pattern)
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"Bad glob_pattern regex: {exc}")

        hits: List[Tuple[float, str, str]] = []
        qwords = set(re.findall(r"[A-Za-z0-9]{3,}", q.lower()))
        if not qwords:
            qwords = set(re.findall(r"[A-Za-z0-9]{2,}", q.lower()))
        if not qwords:
            return ToolResult(ok=True, output_text="No local matches found.", data={"hits": []})

        skip_dirs = {
            ".git",
            ".hg",
            ".svn",
            "__pycache__",
            "venv",
            ".venv",
            "adapters",
            "models",
            "runs_6_1",
            ".idea",
            ".mypy_cache",
            ".pytest_cache",
        }
        extra_skip = str(os.environ.get("THRONGLET_LOCAL_SEARCH_SKIP_DIRS", "") or "").strip()
        if extra_skip:
            for part in extra_skip.split(","):
                p = str(part or "").strip()
                if p:
                    skip_dirs.add(p)

        max_files = max(50, int(os.environ.get("THRONGLET_LOCAL_SEARCH_MAX_FILES", "1200") or 1200))
        max_file_bytes = max(2048, int(os.environ.get("THRONGLET_LOCAL_SEARCH_MAX_FILE_BYTES", "786432") or 786432))
        max_read_chars = max(2048, int(os.environ.get("THRONGLET_LOCAL_SEARCH_MAX_READ_CHARS", "120000") or 120000))

        files_scanned = 0
        q_anchor = sorted(qwords)[0]

        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
            for fn in files:
                if files_scanned >= max_files:
                    break
                if not rx.match(fn):
                    continue
                path = os.path.join(root, fn)
                files_scanned += 1
                try:
                    if os.path.getsize(path) > max_file_bytes:
                        continue
                except Exception:
                    continue
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read(max_read_chars + 1)
                except Exception:
                    continue

                # crude relevance scoring by keyword overlap
                words = set(re.findall(r"[A-Za-z0-9]{3,}", text.lower()))
                inter = len(qwords & words)
                if inter <= 0:
                    continue

                # grab a short snippet around first match
                idx = text.lower().find(q_anchor if q_anchor else q.lower()[:4])
                if idx < 0:
                    idx = 0
                start = max(0, idx - 180)
                end = min(len(text), idx + 220)
                snippet = " ".join(text[start:end].split())
                score = float(inter)
                hits.append((score, path, snippet))
            if files_scanned >= max_files:
                break

        hits.sort(key=lambda x: x[0], reverse=True)
        hits = hits[: max(1, int(max_hits))]

        if not hits:
            return ToolResult(ok=True, output_text="No local matches found.", data={"hits": []})

        lines = []
        out_hits = []
        for score, path, snippet in hits:
            lines.append(f"- {os.path.relpath(path, base_dir)} (score={score:.0f}): {snippet[:240]}")
            out_hits.append({"path": path, "score": score, "snippet": snippet[:800]})
        return ToolResult(
            ok=True,
            output_text="\n".join(lines),
            data={
                "hits": out_hits,
                "search_stats": {
                    "files_scanned": int(files_scanned),
                    "max_files": int(max_files),
                    "max_file_bytes": int(max_file_bytes),
                },
            },
        )


# ----------------------------- Curriculum Editor -----------------------------

class CurriculumEditorTool(Tool):
    name = "curriculum_editor"
    description = "Safely edit a JSON curriculum file (add/update concepts)."

    def run(
        self,
        curriculum_path: str,
        action: str,
        concept_id: str,
        title: Optional[str] = None,
        text: Optional[str] = None,
    ) -> ToolResult:
        p = (curriculum_path or "").strip()
        if not p:
            return ToolResult(ok=False, output_text="", error="Missing curriculum_path")
        action = (action or "").strip().lower()
        cid = (concept_id or "").strip()
        if not cid:
            return ToolResult(ok=False, output_text="", error="Missing concept_id")

        try:
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {"concepts": {}}
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"Failed to read curriculum: {exc}")

        if "concepts" not in data or not isinstance(data["concepts"], dict):
            data["concepts"] = {}

        concepts: Dict[str, Any] = data["concepts"]

        if action not in ("add", "update"):
            return ToolResult(ok=False, output_text="", error="Action must be 'add' or 'update'")

        if action == "add" and cid in concepts:
            return ToolResult(ok=False, output_text="", error=f"Concept '{cid}' already exists.")
        if action == "update" and cid not in concepts:
            # allow creating on update
            concepts[cid] = {}

        obj = concepts.get(cid, {})
        if title is not None:
            obj["title"] = str(title)
        if text is not None:
            obj["text"] = str(text)
        obj.setdefault("id", cid)
        concepts[cid] = obj

        try:
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"Failed to write curriculum: {exc}")

        return ToolResult(ok=True, output_text=f"Curriculum updated: {action} concept '{cid}'.", data={"concept": obj})


# ----------------------------- Memory Tool (hooks) -----------------------------

class MemoryTool(Tool):
    name = "memory"
    description = "Query hippocampus episodic memory (facts + similar episodes)."

    def __init__(self, hippocampus: Any, kernel: Any):
        self.hippocampus = hippocampus
        self.kernel = kernel

    def run(self, query: str, concept_id: Optional[str] = None, top_k: int = 3) -> ToolResult:
        q = (query or "").strip()
        if not q:
            return ToolResult(ok=False, output_text="", error="Empty query")

        episodes = self.hippocampus.retrieve(self.kernel, q, top_k=top_k, concept_id=concept_id)
        facts = self.hippocampus.render_verified_facts()

        lines = []
        if facts:
            lines.append(facts)
        if episodes:
            lines.append("Similar episodes:")
            for ep, sc in episodes:
                lines.append(f"- (sim={sc:.3f}) Student: {ep.student_text[:140]} | Tutor: {ep.tutor_text[:140]}")
        if not lines:
            lines.append("No memory found.")
        return ToolResult(ok=True, output_text="\n".join(lines), data={"num_episodes": len(episodes)})


# ----------------------------- Web + File Tools -----------------------------

def _resolve_safe_path(base_dir: str, user_path: str) -> Tuple[Optional[str], Optional[str]]:
    base = os.path.abspath(base_dir or ".")
    up = (user_path or "").strip()
    if not up:
        return None, "Empty path"
    if os.path.isabs(up):
        cand = os.path.abspath(up)
    else:
        if ".." in up.replace("\\", "/").split("/"):
            return None, "Path traversal not allowed"
        cand = os.path.abspath(os.path.join(base, up))
    if not cand.startswith(base):
        return None, "Path outside sandbox"
    return cand, None


class WebSearchTool61(Tool):
    name = "web.search"
    description = "Search the web (safe, citations)."

    def run(self, query: str, k: int = 5) -> ToolResult:
        if os.environ.get("THRONGLET_EVAL_MODE", "0") == "1":
            return ToolResult(ok=False, output_text="", error="web disabled")
        if os.environ.get("THRONGLET_WEB_TOOL_ENABLED", "1") != "1":
            return ToolResult(ok=False, output_text="", error="web disabled")
        try:
            from zeus_tools_web import WebSearchTool
        except Exception:
            return ToolResult(ok=False, output_text="", error="web backend unavailable")
        q = (query or "").strip()
        if not q:
            return ToolResult(ok=False, output_text="", error="Empty query")
        tool = WebSearchTool()
        try:
            results = tool.search(q, k=int(k))
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"web search failed: {exc}")
        lines = []
        data = []
        for r in results[: max(1, int(k))]:
            lines.append(f"- {r.title} | {r.url} | {r.snippet}")
            data.append({"title": r.title, "url": r.url, "snippet": r.snippet})
        out = "\n".join(lines)[:1500]
        return ToolResult(ok=True, output_text=out, data={"results": data})


class FileReadTool61(Tool):
    name = "file.read"
    description = "Read a file from sandboxed workdir."

    def run(self, path: str) -> ToolResult:
        try:
            from zeus_tools_files import FileTool

            tool = FileTool(root=os.environ.get("THRONGLET_WORKDIR", "."))
            res = tool.read_text(path, max_chars=20000)
            if not res.ok:
                return ToolResult(ok=False, output_text="", error=res.message)
            return ToolResult(ok=True, output_text=res.content or "", data={"path": res.path})
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"read failed: {exc}")


class FileWriteTool61(Tool):
    name = "file.write"
    description = "Write a file into sandboxed workdir."

    def run(self, path: str, content: str) -> ToolResult:
        try:
            from zeus_tools_files import FileTool

            tool = FileTool(root=os.environ.get("THRONGLET_WORKDIR", "."))
            res = tool.write_text(path, content or "")
            if not res.ok:
                return ToolResult(ok=False, output_text="", error=res.message)
            return ToolResult(ok=True, output_text=res.message or "OK", data={"path": res.path})
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"write failed: {exc}")


class FileAppendTool61(Tool):
    name = "file.append"
    description = "Append to a file in sandboxed workdir."

    def run(self, path: str, content: str) -> ToolResult:
        try:
            from zeus_tools_files import FileTool

            tool = FileTool(root=os.environ.get("THRONGLET_WORKDIR", "."))
            res = tool.append_text(path, content or "")
            if not res.ok:
                return ToolResult(ok=False, output_text="", error=res.message)
            return ToolResult(ok=True, output_text=res.message or "OK", data={"path": res.path})
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"append failed: {exc}")


class FileListTool61(Tool):
    name = "file.ls"
    description = "List files in sandboxed workdir."

    def run(self, path: str = ".", max: int = 200) -> ToolResult:
        try:
            from zeus_tools_files import FileTool

            tool = FileTool(root=os.environ.get("THRONGLET_WORKDIR", "."))
            res = tool.list_dir(path)
            if not res.ok:
                return ToolResult(ok=False, output_text="", error=res.message)
            items = res.items or []
            items = items[: max(1, int(max))]
            return ToolResult(ok=True, output_text=", ".join(items), data={"path": res.path, "items": items})
        except Exception as exc:
            return ToolResult(ok=False, output_text="", error=f"list failed: {exc}")
