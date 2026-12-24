"""
task_router_6_1.py

Routes incoming user text to a TaskType.
This is your "generalization gate": tutoring vs tool solve vs coding vs research.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from tasks_6_1 import Task, TaskType


class TaskRouter61:
    def route(self, user_text: str) -> Task:
        t = (user_text or "").strip()
        low = t.lower()

        # curriculum edit intent
        if any(k in low for k in ["add concept", "update concept", "edit curriculum"]):
            return Task(task_type=TaskType.CURRICULUM_EDIT, goal="Edit curriculum safely", metadata={})

        # explicit code requests
        if any(k in low for k in ["write code", "implement", "python function", "fix bug"]) or low.startswith("code:"):
            return Task(task_type=TaskType.CODING, goal="Solve coding request", metadata={})

        # local research intent
        if any(k in low for k in ["search local", "find in files", "lookup in notes", "search file"]):
            return Task(task_type=TaskType.RESEARCH_LOCAL, goal="Search local knowledge", metadata={})

        # tool solve intent: calculations / run python / etc.
        if ("run python" in low) or re.search(r"\bcalculate\b|\bcalc\b|\bevaluate\b", low):
            return Task(task_type=TaskType.TOOL_SOLVE, goal="Use tools to solve problem", metadata={})

        # default: tutoring / QA
        return Task(task_type=TaskType.TUTORING, goal="Tutor/help the user", metadata={})
