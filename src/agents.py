from __future__ import annotations
import uuid
from typing import Type, TypeVar
import ollama
from pydantic import BaseModel, Field, field_validator

from src.schemas import (
    AnswerDraft,
    Assignment,
    BlindGradingPayload,
    DraftScore,
    FeedbackDraft,
    RunLogEntry,
    StudentQuestion,
    SubmissionVersion,
)

MODEL_NAME = "qwen2.5:3b"
T = TypeVar("T", bound=BaseModel)


def _normalize_confidence(v: float) -> float:
    val = float(v)
    if val > 1.0:
        val = val / 100.0
    return max(0.0, min(1.0, val))


class SafeLLMGradeOutput(BaseModel):
    suggested_score: float
    reason_with_quote: str
    exact_quote_from_answer: str
    confidence: float

    @field_validator("confidence", mode="before")
    @classmethod
    def fix_conf(cls, v):
        return _normalize_confidence(v)


class LLMFeedbackOutput(BaseModel):
    feedback_lines: list[str] = Field(min_length=1, max_length=4)


class LLMHelpOutput(BaseModel):
    can_answer_from_notes: bool
    drafted_answer: str
    cited_line_from_notes: str
    confidence: float

    @field_validator("confidence", mode="before")
    @classmethod
    def fix_conf(cls, v):
        return _normalize_confidence(v)


def call_local_agent(
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    agent_name: str,
    target_id: str,
    run_logs: list[RunLogEntry],
    max_retries: int = 1,
) -> T:
    last_error = ""
    for attempt in range(max_retries + 1):
        temp = 0.1 if attempt == 0 else 0.0
        print(f"  -> Calling {agent_name} on {target_id} (attempt {attempt + 1})...", flush=True)
        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=response_model.model_json_schema(),
                options={"temperature": temp, "num_ctx": 2048, "num_predict": 300},
            )
            raw_json = response["message"]["content"]
            parsed = response_model.model_validate_json(raw_json)
            run_logs.append(
                RunLogEntry(
                    agent_or_step=agent_name,
                    target_id=target_id,
                    action=f"LLM structured call (attempt {attempt + 1})",
                    status="SUCCESS",
                    details="Validated JSON against Pydantic schema.",
                )
            )
            return parsed
        except Exception as exc:
            last_error = str(exc)
            run_logs.append(
                RunLogEntry(
                    agent_or_step=agent_name,
                    target_id=target_id,
                    action=f"LLM structured call (attempt {attempt + 1})",
                    status="RETRY_TRIGGERED" if attempt < max_retries else "FAILED",
                    details=f"Caught error: {last_error[:180]}",
                )
            )
    raise RuntimeError(f"{agent_name} failed for {target_id}: {last_error}")


def verify_quote_in_source(quote: str, source_text: str) -> bool:
    q_clean = " ".join(quote.lower().split()).strip("\"'")
    s_clean = " ".join(source_text.lower().split())
    if len(q_clean) < 6:
        return False
    return q_clean in s_clean


def grade_submission_blindly(
    submission: SubmissionVersion,
    assignment: Assignment,
    run_logs: list[RunLogEntry],
) -> list[DraftScore]:
    blind_token = f"BLIND-{uuid.uuid4().hex[:8]}"
    draft_scores: list[DraftScore] = []

    system_prompt = (
        "You are a strict university teaching assistant grading ONE assignment question against a rubric. "
        "You do not know the student's identity. "
        "Copy an exact substring from the student's answer into exact_quote_from_answer to justify your score. "
        "Output confidence as a decimal between 0.0 and 1.0 (lower below 0.70 if unclear)."
    )

    for criterion in assignment.criteria:
        qid = criterion.question_id
        ans_text = submission.answered_questions.get(qid, "").strip()

        if len(ans_text) < 15:
            draft_scores.append(
                DraftScore(
                    submission_id=submission.submission_id,
                    version_number=submission.version_number,
                    question_id=qid,
                    suggested_score=0.0,
                    max_marks=criterion.max_marks,
                    reason="Question skipped or insufficient answer (<15 characters).",
                    evidence_quote="[No answer provided]",
                    quote_verified_in_text=True,
                    confidence=1.0,
                    needs_professor_check=True,
                )
            )
            run_logs.append(
                RunLogEntry(
                    agent_or_step="BlindGraderAgent",
                    target_id=f"{blind_token}:{qid}",
                    action="Deterministic empty-answer check",
                    status="ESCALATED",
                    details="Skipped question flagged for professor review.",
                )
            )
            continue

        payload = BlindGradingPayload(
            blind_submission_token=blind_token,
            version_number=submission.version_number,
            question_id=qid,
            question_prompt=criterion.question_prompt,
            max_marks=criterion.max_marks,
            grading_guidelines=criterion.grading_guidelines,
            student_answer=ans_text[:2500],
        )

        user_prompt = (
            f"Question ({payload.question_id}, Max Marks: {payload.max_marks}): {payload.question_prompt}\n"
            f"Rubric: {payload.grading_guidelines}\n\n"
            f"Student Answer:\n{payload.student_answer}"
        )

        try:
            llm_out = call_local_agent(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=SafeLLMGradeOutput,
                agent_name="BlindGraderAgent",
                target_id=f"{blind_token}:{qid}",
                run_logs=run_logs,
            )
            clamped_score = max(0.0, min(criterion.max_marks, round(llm_out.suggested_score, 1)))
            quote_ok = verify_quote_in_source(llm_out.exact_quote_from_answer, ans_text)

            if not quote_ok:
                run_logs.append(
                    RunLogEntry(
                        agent_or_step="QuoteVerifier",
                        target_id=f"{blind_token}:{qid}",
                        action="Verify evidence quote in student text",
                        status="RETRY_TRIGGERED",
                        details=f"Quote not verbatim in answer ('{llm_out.exact_quote_from_answer[:60]}...'). Flagged for professor check.",
                    )
                )

            needs_check = (llm_out.confidence < 0.75) or (not quote_ok)
            draft_scores.append(
                DraftScore(
                    submission_id=submission.submission_id,
                    version_number=submission.version_number,
                    question_id=qid,
                    suggested_score=clamped_score,
                    max_marks=criterion.max_marks,
                    reason=llm_out.reason_with_quote,
                    evidence_quote=llm_out.exact_quote_from_answer,
                    quote_verified_in_text=quote_ok,
                    confidence=llm_out.confidence,
                    needs_professor_check=needs_check,
                )
            )
        except Exception as exc:
            draft_scores.append(
                DraftScore(
                    submission_id=submission.submission_id,
                    version_number=submission.version_number,
                    question_id=qid,
                    suggested_score=0.0,
                    max_marks=criterion.max_marks,
                    reason=f"Model output failed validation; escalated to professor ({str(exc)[:80]}).",
                    evidence_quote="[Validation Failed]",
                    quote_verified_in_text=False,
                    confidence=0.0,
                    needs_professor_check=True,
                )
            )

    return draft_scores


def draft_student_feedback(
    submission: SubmissionVersion,
    scores: list[DraftScore],
    run_logs: list[RunLogEntry],
) -> FeedbackDraft:
    score_summary = "\n".join(
        f"- {s.question_id}: {s.suggested_score}/{s.max_marks} — {s.reason}"
        for s in scores
    )
    system_prompt = (
        "You are a supportive university professor writing 2 or 3 brief, constructive feedback sentences "
        "for a student's Data Structures assignment. Be specific, encouraging, and clear."
    )
    user_prompt = f"Draft 2-3 feedback sentences based on these question scores:\n{score_summary}"

    try:
        out = call_local_agent(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=LLMFeedbackOutput,
            agent_name="FeedbackAgent",
            target_id=submission.submission_id,
            run_logs=run_logs,
        )
        lines = out.feedback_lines
    except Exception:
        lines = [
            "Thank you for submitting Assignment 3; please review the per-question rubric notes above.",
            "Reach out during TA hours if you have questions about edge cases or complexity justifications.",
        ]

    return FeedbackDraft(
        submission_id=submission.submission_id,
        version_number=submission.version_number,
        student_feedback_lines=lines,
    )


def answer_student_question(
    question: StudentQuestion,
    knowledge_base: str,
    run_logs: list[RunLogEntry],
) -> AnswerDraft:
    system_prompt = (
        "You are the CS201 Course Help Assistant. Answer student questions using ONLY the provided Course Material.\n"
        "STRICT RULES:\n"
        "1. Never guess or invent policies not written in the Course Material. If the answer is not present, set can_answer_from_notes to false.\n"
        "2. Per Rule 5.2, NEVER write assignment solution code (such as reverse_list or is_balanced); explain concepts from the notes instead.\n"
        "3. Copy an exact supporting line from the Course Material into cited_line_from_notes.\n"
        "4. Output confidence as a decimal between 0.0 and 1.0."
    )
    user_prompt = (
        f"COURSE MATERIAL:\n{knowledge_base}\n\n"
        f"STUDENT QUESTION ({question.question_id}): {question.question_text}"
    )

    try:
        out = call_local_agent(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=LLMHelpOutput,
            agent_name="StudentHelpAgent",
            target_id=question.question_id,
            run_logs=run_logs,
        )
        cite_ok = verify_quote_in_source(out.cited_line_from_notes, knowledge_base)
        escalate = (not out.can_answer_from_notes) or (out.confidence < 0.75) or (not cite_ok)

        if escalate:
            run_logs.append(
                RunLogEntry(
                    agent_or_step="StudentHelpAgent",
                    target_id=question.question_id,
                    action="Ground check & escalation routing",
                    status="ESCALATED",
                    details=f"Routed {question.question_id} to TA (in_notes={out.can_answer_from_notes}, cite_verified={cite_ok}, conf={out.confidence}).",
                )
            )

        return AnswerDraft(
            question_id=question.question_id,
            can_answer_from_notes=out.can_answer_from_notes,
            drafted_answer=out.drafted_answer,
            cited_line_from_notes=out.cited_line_from_notes,
            confidence=out.confidence,
            escalate_to_ta=escalate,
        )
    except Exception as exc:
        return AnswerDraft(
            question_id=question.question_id,
            can_answer_from_notes=False,
            drafted_answer="Escalated to TA for manual review.",
            cited_line_from_notes="",
            confidence=0.0,
            escalate_to_ta=True,
        )
