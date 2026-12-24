"""
tasks_6_1.py

General task abstraction layer:
- Represents tasks beyond tutoring: solve a math problem, write code, search local notes, edit curriculum, etc.
- Provides a unified "TaskState" that can feed planner/policies/tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TaskType(str, Enum):
    TUTORING = "tutoring"
    TOOL_SOLVE = "tool_solve"
    CODING = "coding"
    RESEARCH_LOCAL = "research_local"
    CURRICULUM_EDIT = "curriculum_edit"
    GENERAL_QA = "general_qa"


@dataclass
class Task:
    task_type: TaskType
    goal: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskContext:
    """
    Domain-agnostic context passed around.
    """
    user_text: str
    task: Task
    tool_outputs_text: str = ""
    working_memory_text: str = ""
    episodic_memory_text: str = ""
    kg_text: str = ""
