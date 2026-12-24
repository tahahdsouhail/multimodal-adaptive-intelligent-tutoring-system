"""
TutorEnv wrapper for Thronglet 6.1 that exposes intent-friendly API without altering base scoring.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from tutor_env import TutorEnv, WORLD_ACTIONS


class TutorEnv61(TutorEnv):
    """
    Non-breaking subclass that adds intent metadata for the controller.
    Uses base TutorEnv for reward/mastery.
    """

    def apply_tutor_action_intent(
        self,
        action_id: int,
        planner_action_id: Optional[int] = None,
        info_gain: float = 0.0,
    ) -> Dict[str, Any]:
        action_name = WORLD_ACTIONS[action_id]
        concept_id_before = str(getattr(self, "current_concept_id", "") or "")
        concept = self.curriculum.get_concept(concept_id_before)
        env_state = {
            "mastery": dict(self.mastery_snapshot),
            "current_concept_id": concept_id_before,
            "quiz_pending": self.pending_quiz is not None,
            "last_reward": dict(self.last_reward_components),
            "step": self.step_in_episode,
        }
        if hasattr(self, "time_elapsed_sec"):
            env_state["time_elapsed_sec"] = float(self.time_elapsed_sec)
        if hasattr(self, "latency_ema"):
            env_state["latency_ema"] = float(self.latency_ema)
        stuck_pen = float(self.last_reward_components.get("stuck", 0.0))
        env_state["stuck"] = (stuck_pen >= 0.5)
        env_state["confused"] = (0.0 < stuck_pen < 0.5)
        constraints = {"keep_short": True}
        if action_name == "SOCRATIC_QUESTION":
            constraints["ask_question"] = True
        if action_name in {"ASK_STUDENT_TO_TEACH_BACK", "SPACED_RECALL"}:
            constraints["request_student_attempt"] = True

        base = super().apply_tutor_action(action_id, planner_action_id=planner_action_id, info_gain=info_gain)
        concept_id_after = str(getattr(self, "current_concept_id", "") or "")
        if concept_id_after and concept_id_after != concept_id_before:
            env_state["next_concept_id"] = concept_id_after
        return {
            "action_id": action_id,
            "action_name": action_name,
            "tutor_message": base.get("tutor_message", ""),
            # Important: keep this turn anchored to the concept that was active
            # when the action was chosen; auto-advance applies to the next turn.
            "concept_id": concept_id_before,
            "concept_title": concept.title if concept else "",
            "concept_text": concept.text if concept else "",
            "env_state": env_state,
            "constraints": constraints,
        }
