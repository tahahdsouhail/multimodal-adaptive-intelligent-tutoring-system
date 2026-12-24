"""
Assessment factory and graders for Bloom-aligned rubric evaluation.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Optional

from contracts_6_1 import AssessmentSpec, RubricResult, KGContext, BloomLevel, clamp01
from llm_6_1 import LLM, NullLLM
from prompt_builder_6_1 import build_grader_prompt

log = logging.getLogger(__name__)


def _parse_grader_json(raw: str) -> dict:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("grader did not return a JSON object")


def _coerce_grader_result(obj: dict, raw: str, spec: AssessmentSpec) -> RubricResult:
    score = clamp01(float(obj.get("score", 0.0)))
    rationale = str(obj.get("rationale_short", ""))[:200]
    conf = clamp01(float(obj.get("confidence", 0.5)))
    missing = _coerce_missing_prereq(obj.get("missing_prereq"))
    threshold = float(getattr(spec, "passing_threshold", 0.4) or 0.4)
    passed_raw = obj.get("passed")
    # Be lenient and consistent: meeting threshold should count as passed,
    # even if the model returns passed=false.
    if isinstance(passed_raw, bool):
        passed = bool(passed_raw) or (score >= threshold)
    else:
        passed = score >= threshold
    matched_points = [str(x).strip() for x in list(obj.get("matched_points") or []) if str(x).strip()]
    missing_points = [str(x).strip() for x in list(obj.get("missing_points") or []) if str(x).strip()]
    misconceptions = [str(x).strip() for x in list(obj.get("misconceptions") or []) if str(x).strip()]
    next_action = str(obj.get("next_action") or ("advance" if passed else "retry")).strip().lower()
    if next_action not in {"advance", "retry", "remediate"}:
        next_action = "advance" if passed else "retry"
    # If the answer passes threshold, do not keep the learner in retry loops.
    if passed:
        next_action = "advance"
    return RubricResult(
        score=score,
        rationale_short=rationale,
        confidence=conf,
        missing_prereq=missing,
        bloom_level=spec.bloom,
        raw=raw,
        passed=passed,
        matched_points=matched_points[:8],
        missing_points=missing_points[:8],
        misconceptions=misconceptions[:5],
        feedback_to_student=str(obj.get("feedback_to_student") or "").strip()[:320],
        next_action=next_action,
    )


def _coerce_missing_prereq(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        out = value.strip()
        return out or None
    if isinstance(value, (list, tuple)):
        for item in value:
            coerced = _coerce_missing_prereq(item)
            if coerced:
                return coerced
        return None
    if isinstance(value, dict):
        for key in ("concept_id", "id", "name", "title"):
            coerced = _coerce_missing_prereq(value.get(key))
            if coerced:
                return coerced
        return None
    out = str(value).strip()
    return out or None


class AssessmentFactory:
    def make_spec(self, concept_id: str, bloom: BloomLevel, kg: KGContext) -> AssessmentSpec:
        prompt = self._make_prompt(concept_id, bloom, kg)
        notes = f"Bloom={bloom.value}. Focus on evidence and correctness."
        required_points, optional_points = self._rubric_points(bloom, kg)
        return AssessmentSpec(
            concept_id=concept_id,
            bloom=bloom,
            prompt_to_student=prompt,
            rubric_notes=notes,
            target_claims=kg.key_claims[:3],
            prereq_focus=kg.prereqs[0] if kg.prereqs else None,
            question_id=f"{concept_id}:{bloom.value}",
            answer_type=self._answer_type(bloom),
            required_points=required_points,
            optional_points=optional_points,
            passing_threshold=0.4,
        )

    def _answer_type(self, bloom: BloomLevel) -> str:
        if bloom == BloomLevel.REMEMBER:
            return "definition"
        if bloom == BloomLevel.APPLY:
            return "application"
        if bloom in {BloomLevel.ANALYZE, BloomLevel.EVALUATE}:
            return "comparison"
        return "explanation"

    def _rubric_points(self, bloom: BloomLevel, kg: KGContext) -> tuple[list[str], list[str]]:
        title = kg.concept_title or kg.concept_id
        required: list[str] = []
        optional: list[str] = []
        if kg.canonical_definition:
            required.append(f"Accurately states the core definition of {title}.")
        if not required:
            required.append(f"Explains the central idea of {title} correctly.")
        if bloom == BloomLevel.APPLY:
            required.append("Gives a concrete example or scenario where the idea is used.")
        elif bloom == BloomLevel.ANALYZE:
            required.append("Identifies at least one similarity or difference with a related idea.")
        elif bloom == BloomLevel.EVALUATE:
            required.append("States criteria or tradeoffs for judging the idea.")
        # Keep broader course/context claims as optional guidance, not hard blockers.
        for claim in list(kg.key_claims or [])[:3]:
            txt = str(claim or "").strip()
            if txt:
                optional.append(txt)
        for ev in list(getattr(kg, "evidence", []) or [])[:2]:
            txt = str(getattr(ev, "text", "") or "").strip()
            if txt:
                optional.append(re.sub(r"\s+", " ", txt)[:180])
        return required[:5], optional[:4]

    def _make_prompt(self, concept_id: str, bloom: BloomLevel, kg: KGContext) -> str:
        title = kg.concept_title or concept_id
        if bloom == BloomLevel.REMEMBER:
            return f"Briefly define {title} in one sentence."
        if bloom == BloomLevel.UNDERSTAND:
            return f"Explain {title} in your own words and why it matters."
        if bloom == BloomLevel.APPLY:
            return f"Apply {title} to a new example: describe how it works in a scenario of your choice."
        if bloom == BloomLevel.ANALYZE:
            return f"Compare {title} to a related idea: what is similar and different?"
        if bloom == BloomLevel.EVALUATE:
            return f"Judge an approach using {title}: when is it effective, when not, and why?"
        return f"Create a concise example that demonstrates {title} clearly."


class LLMGrader:
    def __init__(self, llm: LLM):
        self.llm = llm or NullLLM()

    def grade(self, student_answer: str, spec: AssessmentSpec, kg: KGContext) -> RubricResult:
        deterministic = _deterministic_grade(student_answer, spec)
        if deterministic is not None:
            return deterministic
        prompt = build_grader_prompt(student_answer, spec, kg)
        try:
            raw = self.llm.generate(prompt, max_tokens=600, temperature=0.0, json_mode=True)
            try:
                obj = _parse_grader_json(raw)
            except Exception:
                repair_prompt = (
                    "Return exactly one valid JSON object for this grading task. "
                    "No prose, no Markdown, no code fences.\n"
                    f"Original grading instructions:\n{prompt}\n\n"
                    f"Your previous invalid output:\n{str(raw or '')[:600]}\n\n"
                    'JSON shape: {"passed": false, "score": 0.0, "confidence": 0.0, '
                    '"matched_points": [], "missing_points": [], "misconceptions": [], '
                    '"rationale_short": "", "feedback_to_student": "", "missing_prereq": null, "next_action": "retry"}'
                )
                raw = self.llm.generate(repair_prompt, max_tokens=600, temperature=0.0, json_mode=True)
                obj = _parse_grader_json(raw)
            return _coerce_grader_result(obj, raw, spec)
        except Exception as exc:
            log.warning("LLM grading failed: %s", exc)
            return RubricResult(
                score=0.0,
                rationale_short=f"LLM grading failed: {exc}",
                confidence=0.0,
                missing_prereq=None,
                bloom_level=spec.bloom,
                passed=False,
                next_action="grading_failed",
                grading_failed=True,
            )


class Grader:
    def __init__(self, llm: Optional[LLM] = None):
        self.llm = llm or NullLLM()
        self.llm_grader = LLMGrader(self.llm)

    def grade(self, student_answer: str, spec: AssessmentSpec, kg: KGContext) -> RubricResult:
        deterministic = _deterministic_grade(student_answer, spec)
        if deterministic is not None:
            return deterministic
        if isinstance(self.llm, NullLLM):
            return RubricResult(
                score=0.0,
                rationale_short="No LLM grader configured.",
                confidence=0.0,
                missing_prereq=None,
                bloom_level=spec.bloom,
                passed=False,
                next_action="grading_failed",
                grading_failed=True,
            )
        return self.llm_grader.grade(student_answer, spec, kg)


def _numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?", str(text or "")):
        try:
            out.append(float(m.group(0)))
        except Exception:
            pass
    return out


def _deterministic_grade(student_answer: str, spec: AssessmentSpec) -> Optional[RubricResult]:
    answer_type = str(getattr(spec, "answer_type", "") or "").strip().lower()
    expected = [str(x).strip() for x in list(getattr(spec, "expected_answers", []) or []) if str(x).strip()]
    if answer_type not in {"numeric", "exact"} or not expected:
        return None
    text = str(student_answer or "").strip()
    threshold = float(getattr(spec, "passing_threshold", 0.51) or 0.51)
    if answer_type == "exact":
        ok = any(text.lower() == e.lower() for e in expected)
        return RubricResult(
            score=1.0 if ok else 0.0,
            rationale_short="Exact deterministic match." if ok else "No exact match.",
            confidence=1.0,
            bloom_level=spec.bloom,
            passed=ok,
            matched_points=expected[:1] if ok else [],
            missing_points=[] if ok else expected[:1],
            feedback_to_student="Correct." if ok else "That does not match the expected answer.",
            next_action="advance" if ok else "retry",
        )
    expected_nums = _numbers(" ".join(expected))
    answer_nums = _numbers(text)
    ok = False
    if expected_nums and answer_nums:
        for a in answer_nums:
            for e in expected_nums:
                tol = max(1e-6, abs(e) * 1e-4)
                if math.isclose(a, e, rel_tol=1e-4, abs_tol=tol):
                    ok = True
                    break
            if ok:
                break
    score = 1.0 if ok else 0.0
    return RubricResult(
        score=score,
        rationale_short="Numeric deterministic match." if ok else "Expected numeric answer not found.",
        confidence=1.0,
        bloom_level=spec.bloom,
        passed=score >= threshold,
        matched_points=expected[:1] if ok else [],
        missing_points=[] if ok else expected[:1],
        feedback_to_student="Correct." if ok else f"Expected a numeric answer matching {expected[0]}.",
        next_action="advance" if ok else "retry",
    )
