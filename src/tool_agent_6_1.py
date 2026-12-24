"""
tool_agent_6_1.py

Tool-using wrapper for Zeus 6.1.
- Detects when to use tools (calculator, python sandbox, local search, curriculum editor, memory)
- Executes tools and returns tool outputs to be included in the tutoring prompt/reply.

By default, it uses a safe heuristic router (no LLM).
Optionally, you can enable LLM tool-planning with strict JSON parsing.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from tools_6_1 import Tool, ToolResult, CalculatorTool, PythonSandboxTool, LocalTextSearchTool, CurriculumEditorTool


@dataclass
class ToolCall:
    tool_name: str
    args: Dict[str, Any]


class ToolAgent61:
    def __init__(self, tools: List[Tool], llm: Optional[Any] = None):
        self.tools: Dict[str, Tool] = {t.name: t for t in tools}
        self.llm = llm  # optional LLM with .generate(prompt)

    # -------------------- Heuristic router --------------------
    def propose_tool_calls(self, user_text: str) -> List[ToolCall]:
        t = (user_text or "").strip()
        low = t.lower()
        calls: List[ToolCall] = []
        defaults_on = os.environ.get("THRONGLET_TOOL_DEFAULTS", "1") == "1"

        # explicit command routing
        if t.startswith("/"):
            if low.startswith("/web "):
                q = t[5:].strip()
                if q:
                    return [ToolCall("web.search", {"query": q, "k": 5})]
            if low.startswith("/read "):
                p = t[6:].strip()
                if p:
                    return [ToolCall("file.read", {"path": p})]
            if low.startswith("/write "):
                body = t[7:].strip()
                if ":::" in body:
                    path, content = body.split(":::", 1)
                else:
                    parts = body.split(None, 1)
                    path, content = (parts[0], parts[1] if len(parts) > 1 else "")
                return [ToolCall("file.write", {"path": path.strip(), "content": content.strip()})]
            if low.startswith("/append "):
                body = t[8:].strip()
                if ":::" in body:
                    path, content = body.split(":::", 1)
                else:
                    parts = body.split(None, 1)
                    path, content = (parts[0], parts[1] if len(parts) > 1 else "")
                return [ToolCall("file.append", {"path": path.strip(), "content": content.strip()})]
            if low.startswith("/ls"):
                path = t[3:].strip()
                return [ToolCall("file.ls", {"path": path or "."})]
            return []

        # calculator
        if any(k in low for k in ["calculate", "calc", "what is", "evaluate", "compute", "derive", "solve", "check", "verify"]) and re.search(r"[\d\)\(][\d\s\+\-\*\/\^\.]", t):
            expr = t
            # attempt to isolate expression after "calculate"
            m = re.search(r"(calculate|calc|evaluate)\s*[:\-]?\s*(.*)$", low)
            if m and m.group(2).strip():
                expr = t[m.start(2):]
            expr = expr.replace("^", "**")
            calls.append(ToolCall("calculator", {"expression": expr.strip()}))
            return calls

        # python sandbox
        if "run python" in low or low.startswith("python:") or "code:" in low or (defaults_on and any(k in low for k in ["simulate", "plot", "approximate"]) and re.search(r"[\d\)\(][\d\s\+\-\*\/\^\.]", t)):
            code = t
            if low.startswith("python:"):
                code = t[len("python:"):].strip()
            if low.startswith("code:"):
                code = t[len("code:"):].strip()
            calls.append(ToolCall("python_sandbox", {"code": code}))
            return calls

        # local search
        if any(k in low for k in ["search file", "search local", "find in files", "lookup in notes"]) or (
            defaults_on and any(k in low for k in ["definition", "according to", "from notes", "from kg", "concept"])
        ):
            # e.g. "search local: gradient descent"
            q = t.split(":", 1)[-1].strip() if ":" in t else t
            calls.append(ToolCall("local_search", {"query": q, "base_dir": ".", "max_hits": 5}))
            return calls

        # memory
        if any(k in low for k in ["from memory", "recall", "what did i say"]):
            calls.append(ToolCall("memory.query", {"query": t, "k": 5}))
            return calls

        # curriculum edit
        if any(k in low for k in ["add concept", "update concept", "edit curriculum"]):
            # expected format: "add concept: id=foo title=... text=..."
            cid = ""
            title = None
            text = None
            m = re.search(r"id\s*=\s*([A-Za-z0-9_\-\.]+)", t)
            if m:
                cid = m.group(1)
            mt = re.search(r"title\s*=\s*(.+?)(?:\s+text\s*=|$)", t)
            if mt:
                title = mt.group(1).strip().strip('"')
            mx = re.search(r"text\s*=\s*(.+)$", t)
            if mx:
                text = mx.group(1).strip().strip('"')
            action = "add" if "add concept" in low else "update"
            if cid:
                calls.append(ToolCall("curriculum_editor", {
                    "curriculum_path": "curriculum.json",
                    "action": action,
                    "concept_id": cid,
                    "title": title,
                    "text": text,
                }))
            return calls

        return calls

    # -------------------- Optional LLM tool planner --------------------
    def llm_plan_tool_calls(self, user_text: str, available_tools: Optional[List[str]] = None) -> List[ToolCall]:
        if self.llm is None:
            return []
        available_tools = available_tools or list(self.tools.keys())

        prompt = (
            "You are a tool router. Decide if a tool should be used.\n"
            "Output STRICT JSON only: {\"calls\": [{\"tool\":\"<name>\",\"args\":{...}}, ...]}.\n"
            f"Allowed tools: {available_tools}\n"
            "Rules:\n"
            "- If no tool needed, output {\"calls\": []}\n"
            "- Never use tools not in Allowed tools.\n"
            "- Keep args minimal.\n"
            f"USER: {user_text}\n"
            "JSON ONLY:"
        )
        raw = self.llm.generate(prompt, temperature=0.0, max_tokens=256) or ""
        raw = raw.strip()
        try:
            obj = json.loads(raw)
            calls = []
            for c in obj.get("calls", []):
                nm = c.get("tool")
                args = c.get("args", {})
                if nm in self.tools and isinstance(args, dict):
                    calls.append(ToolCall(nm, args))
            return calls[:3]
        except Exception:
            return []

    def run_tools(self, calls: List[ToolCall]) -> List[ToolResult]:
        results: List[ToolResult] = []
        for c in calls[:3]:
            tool = self.tools.get(c.tool_name)
            if not tool:
                results.append(ToolResult(ok=False, output_text="", error=f"Unknown tool: {c.tool_name}"))
                continue
            try:
                res = tool.run(**c.args)
            except TypeError as exc:
                res = ToolResult(ok=False, output_text="", error=f"Bad args for {c.tool_name}: {exc}")
            except Exception as exc:
                res = ToolResult(ok=False, output_text="", error=f"Tool {c.tool_name} failed: {exc}")
            results.append(res)
        return results

    def execute(self, calls: List[ToolCall]) -> Tuple[List[ToolResult], List[Dict[str, Any]]]:
        max_calls = int(os.environ.get("THRONGLET_MAX_TOOL_CALLS", "3"))
        max_chars = int(os.environ.get("THRONGLET_MAX_TOOL_CHARS", "4000"))
        results: List[ToolResult] = []
        logs: List[Dict[str, Any]] = []
        for c in calls[: max(1, max_calls)]:
            t0 = time.time() if "time" in globals() else None
            tool = self.tools.get(c.tool_name)
            if tool is None and c.tool_name == "memory.query":
                tool = self.tools.get("memory")
            if not tool:
                res = ToolResult(ok=False, output_text="", error=f"Unknown tool: {c.tool_name}")
            else:
                try:
                    res = tool.run(**c.args)
                except TypeError as exc:
                    res = ToolResult(ok=False, output_text="", error=f"Bad args for {c.tool_name}: {exc}")
                except Exception as exc:
                    res = ToolResult(ok=False, output_text="", error=f"Tool {c.tool_name} failed: {exc}")
            dt_ms = None
            if t0 is not None:
                try:
                    dt_ms = int((time.time() - t0) * 1000)
                except Exception:
                    dt_ms = None
            out = (res.output_text or "")
            if len(out) > max_chars:
                out = out[:max_chars]
                res = ToolResult(ok=res.ok, output_text=out, data=res.data, error=res.error)
            logs.append(
                {
                    "tool_name": c.tool_name,
                    "args": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in (c.args or {}).items()},
                    "ok": res.ok,
                    "dt_ms": dt_ms,
                    "output_preview": out[:800],
                    "error": res.error,
                }
            )
            results.append(res)
        return results, logs

    def maybe_use_tools(self, user_text: str, allow_llm_planner: bool = False) -> Tuple[List[ToolCall], List[ToolResult]]:
        calls = self.propose_tool_calls(user_text)
        if allow_llm_planner and not calls:
            calls = self.llm_plan_tool_calls(user_text)
        results = self.run_tools(calls) if calls else []
        return calls, results

    @staticmethod
    def format_tool_results(results: List[ToolResult], max_chars: int = 800) -> str:
        if not results:
            return ""
        parts = []
        for r in results:
            if r.ok:
                parts.append(f"[TOOL OK]\n{(r.output_text or '').strip()}")
            else:
                parts.append(f"[TOOL ERROR] {r.error}")
        out = "\n\n".join(parts).strip()
        return out[:max_chars]
