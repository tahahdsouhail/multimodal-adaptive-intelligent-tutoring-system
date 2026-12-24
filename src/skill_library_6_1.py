"""
skill_library_6_1.py

A small "skill library" that generalizes across tasks.
Skills are reusable procedures that can be invoked by the router/controller.

Examples:
- solve_with_tools: try tools first, then summarize
- produce_final_answer: combine KG + memory + tool outputs + LLM into final response
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from tasks_6_1 import TaskContext
from tool_agent_6_1 import ToolAgent61
from zeus_thought_6_1 import ZeusThoughtBuilder, SpeechStyle, Claim
from zeus_thought_renderer_6_1 import ZeusThoughtRenderer


class SkillLibrary61:
    def __init__(self, tool_agent: ToolAgent61, llm: Any):
        self.tool_agent = tool_agent
        self.llm = llm
        self.thought_builder = ZeusThoughtBuilder()
        self.thought_renderer = ZeusThoughtRenderer(llm)

    def solve_with_tools(self, ctx: TaskContext, allow_llm_planner: bool = False) -> TaskContext:
        calls, results = self.tool_agent.maybe_use_tools(ctx.user_text, allow_llm_planner=allow_llm_planner)
        ctx.tool_outputs_text = self.tool_agent.format_tool_results(results)
        return ctx

    def produce_final_answer(self, ctx: TaskContext, max_tokens: int = 256) -> str:
        # Convert context into a thought (no identity/persona prompt).
        style = SpeechStyle(directness=0.85, warmth=0.25, humor=0.0, verbosity=0.45, question_budget=0, bullet_budget=8)
        thought = self.thought_builder.build_chat_thought(
            user_text=ctx.user_text,
            chat_history=[],
            tool_outputs_text=ctx.tool_outputs_text or "",
            working_memory_text=ctx.working_memory_text or "",
            episodic_memory_text=ctx.episodic_memory_text or "",
            style=style,
        )
        # If KG text exists, turn it into a couple of claims the renderer can verbalize.
        if ctx.kg_text:
            # Keep claims minimal; ZeusThoughtRenderer will prose them.
            thought.claims = [
                Claim(cid="c0", text=ctx.kg_text[:300], support_eids=[], confidence=0.6),
            ]
        return (self.thought_renderer.render(thought, max_tokens=max_tokens) or "").strip()
