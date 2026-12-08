from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Optional

from src.schemas import (
    AnswerDraft,
    DraftScore,
    FeedbackDraft,
    ReviewStatus,
    RunLogEntry,
    SimilarityFlag,
    SubmissionState,
    SubmissionVersion,
)

DB_PATH = Path("submission_desk.db")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(reset: bool = False) -> None:
    if reset and DB_PATH.exists():
        DB_PATH.unlink()
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                submission_id TEXT,
                version_number INTEGER,
                student_id TEXT,
                state TEXT,
                is_late INTEGER,
                extension_applied INTEGER,
                payload_json TEXT,
                PRIMARY KEY (submission_id, version_number)
            );
            CREATE TABLE IF NOT EXISTS draft_scores (
                submission_id TEXT,
                version_number INTEGER,
                question_id TEXT,
                suggested_score REAL,
                final_score REAL,
                needs_professor_check INTEGER,
                review_status TEXT,
                payload_json TEXT,
                PRIMARY KEY (submission_id, version_number, question_id)
            );
            CREATE TABLE IF NOT EXISTS feedback_drafts (
                submission_id TEXT,
                version_number INTEGER,
                review_status TEXT,
                final_feedback TEXT,
                payload_json TEXT,
                PRIMARY KEY (submission_id, version_number)
            );
            CREATE TABLE IF NOT EXISTS similarity_flags (
                flag_id TEXT PRIMARY KEY,
                review_status TEXT,
                payload_json TEXT
            );
            CREATE TABLE IF NOT EXISTS qa_drafts (
                question_id TEXT PRIMARY KEY,
                escalate_to_ta INTEGER,
                review_status TEXT,
                final_answer TEXT,
                payload_json TEXT
            );
            CREATE TABLE IF NOT EXISTS run_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                agent_or_step TEXT,
                target_id TEXT,
                action TEXT,
                status TEXT,
                details TEXT
            );
            """
        )


def save_submission(sub: SubmissionVersion) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO submissions
            (submission_id, version_number, student_id, state, is_late, extension_applied, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sub.submission_id,
                sub.version_number,
                sub.student_id,
                sub.state.value,
                int(sub.is_late),
                int(sub.extension_applied),
                sub.model_dump_json(),
            ),
        )


def load_all_submissions() -> list[SubmissionVersion]:
    with get_conn() as conn:
        rows = conn.execute("SELECT payload_json FROM submissions ORDER BY submission_id, version_number").fetchall()
    return [SubmissionVersion.model_validate_json(r["payload_json"]) for r in rows]


def update_submission_match_and_state(
    submission_id: str, version_number: int, student_id: Optional[str], new_state: SubmissionState
) -> None:
    for s in load_all_submissions():
        if s.submission_id == submission_id and s.version_number == version_number:
            s.student_id = student_id
            s.state = new_state
            save_submission(s)
            break


def save_draft_score(score: DraftScore, final_score: Optional[float] = None, review_status: ReviewStatus = ReviewStatus.PENDING) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO draft_scores
            (submission_id, version_number, question_id, suggested_score, final_score, needs_professor_check, review_status, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                score.submission_id,
                score.version_number,
                score.question_id,
                score.suggested_score,
                final_score if final_score is not None else score.suggested_score,
                int(score.needs_professor_check),
                review_status.value,
                score.model_dump_json(),
            ),
        )


def load_scores_for_submission(submission_id: str, version_number: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM draft_scores WHERE submission_id = ? AND version_number = ? ORDER BY question_id",
            (submission_id, version_number),
        ).fetchall()
    return [
        {
            "score_obj": DraftScore.model_validate_json(r["payload_json"]),
            "final_score": r["final_score"],
            "review_status": r["review_status"],
        }
        for r in rows
    ]


def save_feedback_draft(fb: FeedbackDraft) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO feedback_drafts
            (submission_id, version_number, review_status, final_feedback, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                fb.submission_id,
                fb.version_number,
                fb.review_status.value,
                fb.final_approved_feedback or "\n".join(fb.student_feedback_lines),
                fb.model_dump_json(),
            ),
        )


def load_feedback_for_submission(submission_id: str, version_number: int) -> Optional[FeedbackDraft]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload_json FROM feedback_drafts WHERE submission_id = ? AND version_number = ?",
            (submission_id, version_number),
        ).fetchone()
    return FeedbackDraft.model_validate_json(row["payload_json"]) if row else None


def save_similarity_flag(flag: SimilarityFlag) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO similarity_flags (flag_id, review_status, payload_json) VALUES (?, ?, ?)",
            (flag.flag_id, flag.review_status.value, flag.model_dump_json()),
        )


def load_all_similarity_flags() -> list[SimilarityFlag]:
    with get_conn() as conn:
        rows = conn.execute("SELECT payload_json FROM similarity_flags ORDER BY flag_id").fetchall()
    return [SimilarityFlag.model_validate_json(r["payload_json"]) for r in rows]


def save_qa_draft(qa: AnswerDraft, final_answer: Optional[str] = None) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO qa_drafts
            (question_id, escalate_to_ta, review_status, final_answer, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                qa.question_id,
                int(qa.escalate_to_ta),
                qa.review_status.value,
                final_answer or qa.drafted_answer,
                qa.model_dump_json(),
            ),
        )


def load_all_qa_drafts() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM qa_drafts ORDER BY question_id").fetchall()
    return [
        {
            "qa_obj": AnswerDraft.model_validate_json(r["payload_json"]),
            "review_status": r["review_status"],
            "final_answer": r["final_answer"],
        }
        for r in rows
    ]


def append_run_logs(logs: list[RunLogEntry]) -> None:
    with get_conn() as conn:
        for entry in logs:
            conn.execute(
                """
                INSERT INTO run_logs (timestamp, agent_or_step, target_id, action, status, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.timestamp.isoformat(),
                    entry.agent_or_step,
                    entry.target_id,
                    entry.action,
                    entry.status,
                    entry.details,
                ),
            )


def load_run_logs() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM run_logs ORDER BY id DESC LIMIT 100").fetchall()
    return [dict(r) for r in rows]
