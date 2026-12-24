"""
Prompt builders for tutor generation and grading in Thronglet 6.1.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from contracts_6_1 import (
    BloomLevel,
    TutorIntent,
    KGContext,
    StudentProfile,
    AssessmentSpec,
    TutorTurn,
    verbosity_to_rule,
)


def bloom_contract_rule(bloom_target: str) -> str:
    """Deterministic, observable behavior contract per Bloom target.

    This is the Layer-3 "instructional style" binding: Bloom is not only logged,
    it modulates what the tutor must do in the message.
    """
    try:
        lv = BloomLevel(bloom_target)
    except Exception:
        lv = BloomLevel.REMEMBER

    if lv == BloomLevel.REMEMBER:
        return "Remember: give a tight definition + 1 key fact. End with 1 short recall question."
    if lv == BloomLevel.UNDERSTAND:
        return "Understand: explain in your own words with a simple analogy. Ask 1 comprehension-check question."
    if lv == BloomLevel.APPLY:
        return "Apply: show a minimal worked example or procedure, then ask the student to apply it to a micro-problem."
    if lv == BloomLevel.ANALYZE:
        return "Analyze: break the idea into parts, compare/contrast, state assumptions. Ask the student to identify a component or relationship."
    if lv == BloomLevel.EVALUATE:
        return "Evaluate: give criteria + tradeoffs, justify a choice. Ask the student to pick an option and justify with criteria."
    return "Create: set constraints and ask the student to design/produce something (plan, solution, variant)."


class PromptBuilder:
    def build_prompt(
        self,
        intent: Dict,
        kg: KGContext,
        student_profile: StudentProfile,
        recent_dialogue: List[TutorTurn],
    ) -> str:
        sys = [
            "You are a concise, supportive tutor.",
            "Ground every reply in the provided evidence and claims.",
            "If uncertain, ask at most one clarifying question and do not repeat a question the student already answered.",
            "If the student makes a clear request (e.g., 'explain <topic>'), answer immediately without extra clarifications.",
            "Speak directly as the tutor; do not describe what you are doing and do not output Bloom tags or meta notes.",
            "If asked about your identity (e.g., your name), answer briefly ('I'm Thronglet, your tutor.') before continuing.",
            verbosity_to_rule(student_profile.verbosity),
            bloom_contract_rule(str(intent.get('bloom_target') or 'remember')),
            "Match the depth to the request: brief for simple asks, fuller for explain/why questions.",
            "When grounded support exists, you may add one intuition sentence, one simple example, one analogy, and one compare/contrast point.",
        ]
        dev = [
            f"Intent: {intent.get('intent')}",
            f"Bloom target: {intent.get('bloom_target')}",
            f"Action: {intent.get('action_name')} ({intent.get('concept',{}).get('title','')})",
        ]
        context_lines = []
        if kg.canonical_definition:
            context_lines.append(f"Definition: {kg.canonical_definition}")
        if kg.key_claims:
            context_lines.append("Key claims: " + "; ".join(kg.key_claims[:3]))
        if kg.prereqs:
            context_lines.append("Prereqs: " + ", ".join(kg.prereqs[:2]))
        if kg.evidence:
            ev = " | ".join(sn.text for sn in kg.evidence[:3])
            context_lines.append("Evidence: " + ev)
        if kg.worked_examples:
            context_lines.append("Worked examples: " + " | ".join(kg.worked_examples[:2]))
        if kg.summary:
            context_lines.append("Summary: " + kg.summary[:300])

        history = "\n".join(
            [f"Student: {t.student_text}\nTutor: {t.tutor_text}" for t in recent_dialogue[-3:]]
        )

        return "\n".join(
            [
                "SYSTEM:\n" + "\n".join(sys),
                "DEVELOPER:\n" + "\n".join(dev),
                "CONTEXT:\n" + "\n".join(context_lines),
                "RECENT_DIALOGUE:\n" + (history or "None"),
                "USER:\nCompose the next tutor reply that follows the intent and Bloom target.",
            ]
        )

    def build_grounded_expansion_prompt(
        self,
        *,
        packet: Dict[str, Any],
        extra_context: str = "",
        style: Optional[Dict[str, Any]] = None,
    ) -> str:
        style = dict(style or {})
        verbosity = str(style.get("verbosity") or "normal").strip().lower() or "normal"
        tone = str(style.get("tone") or "clear tutor").strip() or "clear tutor"
        answer_mode = str(packet.get("answer_mode") or "lesson_explain").strip().lower()
        direct_answer = answer_mode == "direct_answer"
        assessment_prompt = str(packet.get("assessment_prompt") or "").strip()
        request_flags = dict(packet.get("request_flags") or {})
        semantic_intent = dict(packet.get("semantic_intent") or {})
        explanation_style = str(semantic_intent.get("explanation_style") or "").strip().lower()
        wants_analogy = bool(request_flags.get("wants_analogy"))
        wants_example = bool(request_flags.get("wants_example"))
        wants_compare = bool(request_flags.get("wants_compare"))
        wants_depth = bool(request_flags.get("wants_depth"))
        structure = [
            "1. Give the direct answer first.",
            "2. Add intuition in plain language.",
            "3. Add one simple example if the packet supports it.",
            "4. Do not ask a check question unless an official assessment prompt is provided.",
        ]
        if direct_answer:
            structure[0] = "1. Answer the student's question immediately."
        if wants_compare:
            structure[0] = "1. Start by directly comparing the requested ideas."
        if wants_analogy:
            structure[1] = "2. Use one clear analogy, then map it back to the real concept."
        if wants_example:
            structure[2] = "3. Include one concrete example, not just an abstract description."
        if explanation_style == "simplified":
            structure[1] = "2. Explain it in plain language first, with minimal jargon."
        elif explanation_style == "step_by_step":
            structure[2] = "3. Walk through the idea step by step."
        elif explanation_style == "equation":
            structure[2] = "3. Include the key equation and explain what each part means."
        if assessment_prompt:
            structure[-1] = "4. Do not add a new check question because the official assessment prompt will follow."
        if verbosity == "detailed":
            depth_rule = "Use enough detail to teach clearly, but stay grounded."
        elif verbosity == "concise":
            depth_rule = "Keep it compact, but do not reduce the answer to fragments."
        else:
            depth_rule = "Use moderate detail with smooth transitions."
        if wants_depth and verbosity != "concise":
            depth_rule = "Use richer detail and smooth teaching depth, but stay grounded."

        sections = [
            "SYSTEM:",
            "You are Zeus tutor.",
            "Your job is to turn a grounded teaching packet into natural, student-facing explanation.",
            "Use only the facts in the packet and context.",
            "You may paraphrase, add one intuition sentence, one simple example, one analogy, and one compare/contrast point if they stay consistent with the packet.",
            "When the student explicitly asks for an analogy, example, or comparison, satisfy that request shape before you ask anything back.",
            "You may use a familiar outside domain for one analogy if the mapping stays faithful to the grounded facts.",
            "Do not invent unsupported facts, names, prerequisites, equations, or claims.",
            "Preserve equations exactly when present.",
            "Do not use Markdown or LaTeX math delimiters such as $...$, $$...$$, \\(...\\), or \\[...\\].",
            "Write equations in plain terminal-friendly text on their own line.",
            "For each key equation, include one ASCII/plain line prefixed with 'ASCII:'.",
            "Do not mention internal plans, policies, JSON, Bloom tags, or hidden process.",
            "Prefer smooth, connected teaching prose over note-like fragments.",
            "Prefer 2-4 short connected paragraphs unless the packet is procedural or assessment-heavy.",
            "Use transitions so the explanation flows naturally from answer -> intuition -> example.",
            f"Tone: {tone}.",
            depth_rule,
            "STRUCTURE:",
            *structure,
            "GROUNDED_PACKET_JSON_BEGIN",
            json.dumps(packet, ensure_ascii=False, sort_keys=True),
            "GROUNDED_PACKET_JSON_END",
        ]
        if extra_context:
            sections.extend(
                [
                    "CONTEXT:",
                    str(extra_context)[:3200],
                ]
            )
        sections.extend(
            [
                "OUTPUT:",
                "If useful, include exactly one brief analogy.",
                "If useful, include exactly one compare/contrast sentence.",
                "If useful, include exactly one simple example grounded in the packet.",
                "Do not ask the learner a new question unless the packet includes an official assessment_prompt.",
                "Honor the student's requested explanation style when one is explicit.",
                "Write only the final student-facing answer.",
            ]
        )
        return "\n".join(sections)

    def repair_bloom_contract(self, text: str, bloom_target: BloomLevel) -> str:
        return repair_bloom_contract(text, bloom_target)


def build_grader_prompt(student_answer: str, spec: AssessmentSpec, kg: KGContext) -> str:
    required_points = list(getattr(spec, "required_points", []) or [])
    optional_points = list(getattr(spec, "optional_points", []) or [])
    expected_answers = list(getattr(spec, "expected_answers", []) or [])
    threshold = float(getattr(spec, "passing_threshold", 0.65) or 0.65)
    return (
        "You are an expert grader. Output exactly one JSON object and nothing else. "
        "Do not use Markdown, code fences, prose, or explanations outside JSON. "
        "Grade only the student's answer to the official assessment. "
        "Do not teach, do not ask a follow-up question, and do not be stricter than the rubric.\n"
        "Required keys: passed, score, confidence, matched_points, missing_points, misconceptions, "
        "rationale_short, feedback_to_student, missing_prereq, next_action.\n"
        "next_action must be one of: advance, retry, remediate.\n"
        f"Bloom target: {spec.bloom.value}. Rubric: {spec.rubric_notes}\n"
        f"Question id: {getattr(spec, 'question_id', '')}\n"
        f"Answer type: {getattr(spec, 'answer_type', 'explanation')}\n"
        f"Passing threshold: {threshold:.2f}\n"
        f"Official assessment prompt: {spec.prompt_to_student}\n"
        f"Expected answers, if exact/numeric: {json.dumps(expected_answers, ensure_ascii=False)}\n"
        f"Required rubric points: {json.dumps(required_points, ensure_ascii=False)}\n"
        f"Optional rubric points: {json.dumps(optional_points, ensure_ascii=False)}\n"
        f"Target claims: {json.dumps(list(spec.target_claims or []), ensure_ascii=False)}\n"
        f"Definition: {kg.canonical_definition}\n"
        f"Key claims: {json.dumps(list(kg.key_claims or []), ensure_ascii=False)}\n"
        f"Student answer: {student_answer}\n"
        "Scoring rules:\n"
        "- passed=true when score >= passing threshold and no critical misconception is present.\n"
        "- Award partial credit for correct paraphrases; exact wording is not required.\n"
        "- If the answer is short but directly correct, pass it.\n"
        "- Use missing_points for required rubric points not covered.\n"
        "- Use misconceptions only for actual incorrect claims, not omissions.\n"
        "- If score >= passing threshold, treat the answer as correct.\n"
        "- If the answer has some correct ideas but misses required parts, treat it as partially correct.\n"
        "- If the answer is mostly wrong or includes a core misconception, treat it as incorrect.\n"
        "- Write rationale_short as one short sentence starting with exactly one label: Correct:, Partially correct:, or Incorrect:.\n"
        "- Write feedback_to_student in simple language: explain why the answer is correct, partially correct, or wrong, and mention the main missing point or misconception.\n"
        "- Use next_action=advance for correct, retry for partially correct, and remediate for incorrect answers with misconceptions.\n"
        'Return format: {"passed": false, "score": 0.0, "confidence": 0.0, '
        '"matched_points": [], "missing_points": [], "misconceptions": [], '
        '"rationale_short": "", "feedback_to_student": "", "missing_prereq": null, "next_action": "retry"}\n'
        "JSON ONLY:"
    )


def repair_bloom_contract(text: str, bloom_target: BloomLevel) -> str:
    """
    Minimal validator/repair to enforce Bloom structure without heavy rewriting.
    """
    if not text:
        return text
    lower = text.lower()
    if bloom_target == BloomLevel.REMEMBER and "definition" not in lower:
        text = "Definition: " + text
    if bloom_target == BloomLevel.UNDERSTAND and "analogy" not in lower and "like" not in lower:
        text = text + "\nAnalogy: think of it like a familiar process."
    if bloom_target == BloomLevel.APPLY and "example" not in lower:
        text = text + "\nExample: apply it to a small input and state the output."
    if bloom_target == BloomLevel.ANALYZE and "assumption" not in lower and "compare" not in lower:
        text = text + "\nCompare parts or state an assumption explicitly."
    if bloom_target == BloomLevel.EVALUATE and "criteria" not in lower and "tradeoff" not in lower:
        text = text + "\nCriteria: state one tradeoff and justify a choice."
    if bloom_target == BloomLevel.CREATE and "design" not in lower and "constraints" not in lower:
        text = text + "\nConstraints: propose a design within one constraint."
    return text.strip()
