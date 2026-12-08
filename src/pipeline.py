from __future__ import annotations
from src.agents import (
    answer_student_question,
    draft_student_feedback,
    grade_submission_blindly,
)
from src.database import (
    append_run_logs,
    init_db,
    save_draft_score,
    save_feedback_draft,
    save_qa_draft,
    save_similarity_flag,
    save_submission,
)
from src.ingestion import (
    ingest_all_submissions,
    load_assignment_and_rubric,
    load_course_knowledge_base,
    load_student_questions,
    load_students,
)
from src.schemas import RunLogEntry, SubmissionState


def run_full_desk_pipeline(reset_db: bool = True) -> dict:
    init_db(reset=reset_db)
    logs: list[RunLogEntry] = []

    students = load_students()
    assignment = load_assignment_and_rubric()
    questions = load_student_questions()
    kb = load_course_knowledge_base()

    submissions, sim_flags = ingest_all_submissions(students)
    logs.append(
        RunLogEntry(
            agent_or_step="DeterministicIngestion",
            target_id="BATCH-A3",
            action="Ingest, normalize rolls, check deadlines & similarity",
            status="SUCCESS",
            details=f"Processed {len(submissions)} submissions and found {len(sim_flags)} similarity flag(s).",
        )
    )

    for flag in sim_flags:
        save_similarity_flag(flag)

    latest_ver: dict[str, int] = {}
    for s in submissions:
        if s.student_id:
            latest_ver[s.student_id] = max(latest_ver.get(s.student_id, 0), s.version_number)

    for sub in submissions:
        is_latest = (sub.student_id is None) or (sub.version_number == latest_ver[sub.student_id])

        if sub.student_id and is_latest and sub.state in {
            SubmissionState.READY_TO_ASSESS,
            SubmissionState.NEEDS_PROF_CHECK,
        }:
            scores = grade_submission_blindly(sub, assignment, logs)
            for sc in scores:
                save_draft_score(sc)

            fb = draft_student_feedback(sub, scores, logs)
            save_feedback_draft(fb)

            any_flag = any(sc.needs_professor_check for sc in scores) or (
                sub.state == SubmissionState.NEEDS_PROF_CHECK
            )
            sub.state = (
                SubmissionState.NEEDS_PROF_CHECK
                if any_flag
                else SubmissionState.DRAFT_READY
            )

        save_submission(sub)

    for q in questions:
        ans = answer_student_question(q, kb, logs)
        save_qa_draft(ans)

    append_run_logs(logs)
    return {
        "submissions_count": len(submissions),
        "similarity_flags_count": len(sim_flags),
        "questions_count": len(questions),
        "logs_count": len(logs),
    }
