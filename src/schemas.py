from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class SubmissionState(str, Enum):
    RECEIVED = "received"
    NEEDS_MATCHING = "needs_matching"
    READY_TO_ASSESS = "ready_to_assess"
    DRAFT_READY = "draft_ready"
    NEEDS_PROF_CHECK = "needs_prof_check"
    APPROVED = "approved"
    FEEDBACK_SENT = "feedback_sent"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    EDITED_AND_APPROVED = "edited_and_approved"
    ESCALATED_TO_TA = "escalated_to_ta"


class Evidence(BaseModel):
    field_name: str
    extracted_value: str
    source_file: str
    source_quote: str
    confidence: float = Field(ge=0.0, le=1.0)
    method: str


class RubricCriterion(BaseModel):
    question_id: str
    question_prompt: str
    max_marks: float
    grading_guidelines: str


class Assignment(BaseModel):
    assignment_id: str
    title: str
    deadline: datetime
    word_limit: Optional[int] = None
    criteria: list[RubricCriterion]


class Student(BaseModel):
    student_id: str
    full_name: str
    official_email: str
    aliases: list[str] = Field(default_factory=list)
    extended_deadline: Optional[datetime] = None


class SubmissionVersion(BaseModel):
    version_number: int
    submission_id: str
    student_id: Optional[str] = None
    student_match_confidence: float = 0.0
    raw_files: list[str]
    extracted_text: str
    received_at: datetime
    is_late: bool
    late_by_minutes: int = 0
    extension_applied: bool = False
    answered_questions: dict[str, str]
    missing_questions: list[str]
    state: SubmissionState = SubmissionState.RECEIVED
    evidence_log: list[Evidence] = Field(default_factory=list)


class BlindGradingPayload(BaseModel):
    blind_submission_token: str
    version_number: int
    question_id: str
    question_prompt: str
    max_marks: float
    grading_guidelines: str
    student_answer: str


class LLMGradeOutput(BaseModel):
    suggested_score: float
    reason_with_quote: str
    exact_quote_from_answer: str
    confidence: float = Field(ge=0.0, le=1.0)


class DraftScore(BaseModel):
    submission_id: str
    version_number: int
    question_id: str
    suggested_score: float
    max_marks: float
    reason: str
    evidence_quote: str
    quote_verified_in_text: bool
    confidence: float
    needs_professor_check: bool


class FeedbackDraft(BaseModel):
    submission_id: str
    version_number: int
    student_feedback_lines: list[str]
    review_status: ReviewStatus = ReviewStatus.PENDING
    final_approved_feedback: Optional[str] = None


class SimilarityFlag(BaseModel):
    flag_id: str
    submission_a_id: str
    submission_b_id: str
    similarity_score: float
    matching_passage_a: str
    matching_passage_b: str
    review_status: ReviewStatus = ReviewStatus.PENDING


class StudentQuestion(BaseModel):
    question_id: str
    student_identifier: str
    question_text: str


class AnswerDraft(BaseModel):
    question_id: str
    can_answer_from_notes: bool
    drafted_answer: str
    cited_line_from_notes: str
    confidence: float
    escalate_to_ta: bool
    review_status: ReviewStatus = ReviewStatus.PENDING


class RunLogEntry(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    agent_or_step: str
    target_id: str
    action: str
    status: str
    details: str
