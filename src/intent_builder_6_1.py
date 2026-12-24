"""
Intent builder mapping WORLD_ACTIONS to TutorIntent with Bloom context.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from contracts_6_1 import (
    TutorIntent,
    AssessmentSpec,
    KGContext,
    BloomLevel,
    StudentProfile,
)
from tutor_env import WORLD_ACTIONS


class IntentBuilder:
    def build(
        self,
        action_id: int,
        action_name: str,
        concept_id: str,
        concept_title: str,
        bloom_target: BloomLevel,
        kg: KGContext,
        student_profile: StudentProfile,
        env_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        intent = self._map_intent(action_name)
        is_assessment = action_name in self.assessment_actions
        
        # Determine if we should pivot to a prerequisite based on env_state signals
        prereq_focus = None
        if (env_state.get("stuck") or env_state.get("confused")) and kg.prereqs:
            prereq_focus = kg.prereqs[0]
            # If student is stuck, force the intent to PREREQ if appropriate
            if action_name == "REVIEW_PREREQ":
                intent = TutorIntent.PREREQ

        spec = None
        if is_assessment:
            spec = AssessmentSpec(
                concept_id=concept_id,
                bloom=bloom_target,
                prompt_to_student="",  # To be filled by PromptBuilder
                rubric_notes="auto",
                prereq_focus=prereq_focus,
                target_claims=kg.key_claims[:3] if kg.key_claims else [],
            )

        return {
            "intent": intent,
            "is_assessment": is_assessment,
            "assessment_spec": spec,
            "prereq_focus_id": prereq_focus,
            "constraints": {
                "verbosity": student_profile.verbosity,
                "ask_question": intent in (TutorIntent.SOCRATIC, TutorIntent.QUIZ, TutorIntent.TEACH_BACK),
            },
            "env_state": env_state,
            "kg": kg,
            "bloom_target": bloom_target,
            "action_id": action_id,
            "action_name": action_name,
        }


class IntentBuilder61(IntentBuilder):
    def __init__(self):
        self.assessment_actions = {
            "ASK_CHECKPOINT_QUIZ",
            "SPACED_RECALL",
            "ASK_STUDENT_TO_TEACH_BACK",
            "DIAGNOSTIC_PROBE",
        }

    

    def _map_intent(self, action_name: str) -> TutorIntent:
        mapping = {
            "EXPLAIN_SIMPLE": TutorIntent.EXPLAIN,
            "EXPLAIN_ANALOGY": TutorIntent.ANALOGY,
            "SOCRATIC_QUESTION": TutorIntent.SOCRATIC,
            "GIVE_HINT": TutorIntent.HINT,
            "GIVE_EXAMPLE": TutorIntent.EXAMPLE,
            "ASK_CHECKPOINT_QUIZ": TutorIntent.QUIZ,
            "DIAGNOSTIC_PROBE": TutorIntent.QUIZ,

            "REVIEW_PREREQ": TutorIntent.PREREQ,
            "SPACED_RECALL": TutorIntent.SPACED_RECALL,
            "CHANGE_DIFFICULTY_DOWN": TutorIntent.DIFF_DOWN,
            "CHANGE_DIFFICULTY_UP": TutorIntent.DIFF_UP,
            "SUMMARIZE_KEYPOINTS": TutorIntent.SUMMARY,
            "ASK_STUDENT_TO_TEACH_BACK": TutorIntent.TEACH_BACK,
        }
        return mapping.get(action_name, TutorIntent.OTHER)

    def build(
        self,
        action_id: int,
        action_name: str,
        concept_id: str,
        concept_title: str,
        bloom_target: BloomLevel,
        kg: KGContext,
        student_profile: StudentProfile,
        env_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        intent = self._map_intent(action_name)
        is_assessment = action_name in self.assessment_actions
        prereq_focus = None
        if env_state.get("stuck") and kg.prereqs:
            prereq_focus = kg.prereqs[0]

        spec = None
        if is_assessment:
            spec = AssessmentSpec(
                concept_id=concept_id,
                bloom=bloom_target,
                prompt_to_student="",
                rubric_notes="auto",
                prereq_focus=prereq_focus,
                target_claims=kg.key_claims[:3],
            )

        return {
            "intent": intent,
            "is_assessment": is_assessment,
            "assessment_spec": spec,
            "prereq_focus_id": prereq_focus,
            "constraints": {
                "verbosity": student_profile.verbosity,
                "ask_question": intent in (TutorIntent.SOCRATIC, TutorIntent.TEACH_BACK),
            },
            "env_state": env_state,
            "kg": kg,
            "bloom_target": bloom_target,
            "action_id": action_id,
            "action_name": action_name,
            "concept": {"id": concept_id, "title": concept_title},
        }

