import streamlit as st
from src.database import (
    DB_PATH,
    append_run_logs,
    load_all_qa_drafts,
    load_all_similarity_flags,
    load_all_submissions,
    load_feedback_for_submission,
    load_run_logs,
    load_scores_for_submission,
    save_draft_score,
    save_feedback_draft,
    save_qa_draft,
    save_similarity_flag,
    save_submission,
    update_submission_match_and_state,
)
from src.ingestion import load_students
from src.pipeline import run_full_desk_pipeline
from src.schemas import ReviewStatus, RunLogEntry, SubmissionState

st.set_page_config(page_title="CS201 Submission Desk", layout="wide")
st.title("CS201 Submission Desk — Agentic TA & Grading Assistant")
st.caption("Local Model: qwen2.5:3b (Ollama) | Structural Blind Marking | Human-in-the-Loop Approval")

with st.sidebar:
    st.header("Pipeline Controls")
    if st.button("Run / Reset Full Desk Pipeline", type="primary", use_container_width=True):
        with st.spinner("Ingesting files, running blind grader & help desk on local qwen2.5:3b..."):
            stats = run_full_desk_pipeline(reset_db=True)
        st.success(
            f"Done! {stats['submissions_count']} submissions, "
            f"{stats['similarity_flags_count']} similarity flags, "
            f"{stats['questions_count']} student questions."
        )
        st.rerun()

    if not DB_PATH.exists():
        st.info("Click **Run / Reset Full Desk Pipeline** above to process the data pack.")
        st.stop()

submissions = load_all_submissions()
sim_flags = load_all_similarity_flags()
qa_drafts = load_all_qa_drafts()
students = load_students()
student_lookup = {f"{s.student_id} — {s.full_name}": s.student_id for s in students}

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Records", len(submissions))
col2.metric("Needs Matching (TA)", sum(1 for s in submissions if s.state == SubmissionState.NEEDS_MATCHING))
col3.metric("Needs Prof Check", sum(1 for s in submissions if s.state == SubmissionState.NEEDS_PROF_CHECK))
col4.metric("Draft Ready", sum(1 for s in submissions if s.state == SubmissionState.DRAFT_READY))
col5.metric("Approved / Sent", sum(1 for s in submissions if s.state in {SubmissionState.APPROVED, SubmissionState.FEEDBACK_SENT}))

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Queue & TA Matching",
        "2. Blind Grading & Prof Approval",
        "3. Similarity Flags",
        "4. Student Help Desk",
        "5. Audit Run Logs",
    ]
)

with tab1:
    st.subheader("Submission Queue by State")
    state_filter = st.selectbox("Filter by Queue State", ["ALL"] + [s.value for s in SubmissionState])
    filtered = [s for s in submissions if state_filter == "ALL" or s.state.value == state_filter]

    for sub in filtered:
        label = (
            f"[{sub.state.value.upper()}] {sub.submission_id} (v{sub.version_number}) | "
            f"Student: {sub.student_id or 'UNKNOWN'} | Files: {', '.join(sub.raw_files)} | "
            f"{'LATE' if sub.is_late else 'ON TIME'}"
            f"{' (Extension Applied)' if sub.extension_applied else ''}"
        )
        with st.expander(label):
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown("**Evidence & Provenance Log:**")
                for ev in sub.evidence_log:
                    st.write(
                        f"- {ev.field_name} = **{ev.extracted_value}** "
                        f"*(Source: {ev.source_file} — \"{ev.source_quote}\" | conf: {ev.confidence})*"
                    )
                if sub.missing_questions:
                    st.warning(f"Missing/Skipped Questions: {', '.join(sub.missing_questions)}")
            with c2:
                if sub.state == SubmissionState.NEEDS_MATCHING:
                    st.error("Ambiguous or unmatched identity — TA action required:")
                    chosen_label = st.selectbox(
                        "Assign Student",
                        list(student_lookup.keys()),
                        key=f"match_{sub.submission_id}_{sub.version_number}",
                    )
                    if st.button("Confirm Match", key=f"btn_match_{sub.submission_id}_{sub.version_number}"):
                        chosen_sid = student_lookup[chosen_label]
                        update_submission_match_and_state(
                            sub.submission_id,
                            sub.version_number,
                            chosen_sid,
                            SubmissionState.READY_TO_ASSESS,
                        )
                        append_run_logs(
                            [
                                RunLogEntry(
                                    agent_or_step="HumanTA",
                                    target_id=sub.submission_id,
                                    action="Resolved ambiguous student match",
                                    status="APPROVED",
                                    details=f"TA matched {sub.submission_id} to {chosen_sid}.",
                                )
                            ]
                        )
                        st.rerun()

with tab2:
    st.subheader("Professor Grading & Feedback Review")
    gradable = [
        s
        for s in submissions
        if s.student_id
        and s.state
        in {
            SubmissionState.DRAFT_READY,
            SubmissionState.NEEDS_PROF_CHECK,
            SubmissionState.APPROVED,
            SubmissionState.FEEDBACK_SENT,
        }
    ]
    if not gradable:
        st.info("No graded submissions available yet.")
    else:
        options = {
            f"{s.submission_id} (v{s.version_number}) — {s.student_id} [{s.state.value}]": s
            for s in gradable
        }
        selected_key = st.selectbox("Select Submission to Review", list(options.keys()))
        sub = options[selected_key]

        st.info(
            f"**Status:** {sub.state.value} | **Late:** {sub.is_late} ({sub.late_by_minutes} mins) | "
            f"**Extension Applied:** {sub.extension_applied} | **Files:** {', '.join(sub.raw_files)}"
        )

        scores = load_scores_for_submission(sub.submission_id, sub.version_number)
        updated_scores = {}
        total_awarded = 0.0
        total_max = 0.0

        for item in scores:
            sc = item["score_obj"]
            total_max += sc.max_marks
            with st.container(border=True):
                h1, h2 = st.columns([3, 1])
                with h1:
                    flag_badge = "⚠️ PROF CHECK NEEDED" if sc.needs_professor_check else "✅ Verified"
                    st.markdown(f"### {sc.question_id} — {flag_badge} (Confidence: {sc.confidence:.2f})")
                    st.write(f"**AI Reason:** {sc.reason}")
                    st.caption(
                        f"Evidence Quote (erified={sc.quote_verified_in_text}): \"{sc.evidence_quote}\""
                    )
                    with st.expander("View Student Answer"):
                        st.code(sub.answered_questions.get(sc.question_id, "[Empty]"))
                with h2:
                    new_val = st.number_input(
                        f"Marks (/{sc.max_marks})",
                        min_value=0.0,
                        max_value=float(sc.max_marks),
                        value=float(item["final_score"]),
                        step=0.5,
                        key=f"sc_{sub.submission_id}_{sub.version_number}_{sc.question_id}",
                    )
                    updated_scores[sc.question_id] = (sc, new_val)
                    total_awarded += new_val

        st.markdown(f"#### Total Raw Score: **{total_awarded} / {total_max}**")

        fb = load_feedback_for_submission(sub.submission_id, sub.version_number)
        default_fb = (
            fb.final_approved_feedback
            if (fb and fb.final_approved_feedback)
            else ("\n".join(fb.student_feedback_lines) if fb else "")
        )
        edited_fb = st.text_area("Drafted Student Feedback (Editable before approval)", value=default_fb, height=110)

        b1, b2 = st.columns(2)
        if b1.button("Approve Grades", type="primary", use_container_width=True):
            for qid, (sc_obj, final_val) in updated_scores.items():
                save_draft_score(sc_obj, final_score=final_val, review_status=ReviewStatus.APPROVED)
            if fb:
                fb.review_status = ReviewStatus.APPROVED
                fb.final_approved_feedback = edited_fb
                save_feedback_draft(fb)
            sub.state = SubmissionState.APPROVED
            save_submission(sub)
            append_run_logs(
                [
                    RunLogEntry(
                        agent_or_step="HumanProfessor",
                        target_id=f"{sub.submission_id}-v{sub.version_number}",
                        action="Approved marks & feedback",
                        status="APPROVED",
                        details=f"Final raw total = {total_awarded}/{total_max}.",
                    )
                ]
            )
            st.success("Grades approved!")
            st.rerun()

        if b2.button("Approve & Send Feedback", use_container_width=True):
            sub.state = SubmissionState.FEEDBACK_SENT
            save_submission(sub)
            append_run_logs(
                [
                    RunLogEntry(
                        agent_or_step="HumanProfessor",
                        target_id=f"{sub.submission_id}-v{sub.version_number}",
                        action="Sent approved feedback to student",
                        status="SUCCESS",
                        details="Transitioned state to FEEDBACK_SENT.",
                    )
                ]
            )
            st.success("Feedback marked as sent!")
            st.rerun()

with tab3:
    st.subheader("High-Overlap Submission Pairs (For Professor Review)")
    st.caption("Per Rule 4.2, the system surfaces matching passages side-by-side without labeling misconduct.")
    if not sim_flags:
        st.info("No pairs exceeded the similarity threshold.")
    for flag in sim_flags:
        with st.container(border=True):
            st.markdown(
                f"**{flag.flag_id}** | Cosine Similarity: **{flag.similarity_score:.1%}** | "
                f"Status: {flag.review_status.value}"
            )
            c1, c2 = st.columns(2)
            c1.markdown(f"**{flag.submission_a_id}**")
            c1.code(flag.matching_passage_a)
            c2.markdown(f"**{flag.submission_b_id}**")
            c2.code(flag.matching_passage_b)
            if st.button(f"Mark {flag.flag_id} Reviewed by Professor", key=f"sim_{flag.flag_id}"):
                flag.review_status = ReviewStatus.APPROVED
                save_similarity_flag(flag)
                st.rerun()

with tab4:
    st.subheader("Grounded Student Q&A Queue")
    for item in qa_drafts:
        qa = item["qa_obj"]
        badge = "🚨 ESCALATED TO TA" if qa.escalate_to_ta else "✅ Grounded in Course Material"
        with st.container(border=True):
            st.markdown(f"**{qa.question_id}** — {badge} | Review: {item['review_status']}")
            st.caption(f"Cited Line: \"{qa.cited_line_from_notes}\" (Confidence: {qa.confidence:.2f})")
            edited_ans = st.text_area(
                "Drafted Reply",
                value=item["final_answer"],
                key=f"qa_txt_{qa.question_id}",
                height=85,
            )
            if st.button(f"Approve & Send Reply ({qa.question_id})", key=f"qa_btn_{qa.question_id}"):
                qa.review_status = ReviewStatus.APPROVED
                save_qa_draft(qa, final_answer=edited_ans)
                append_run_logs(
                    [
                        RunLogEntry(
                            agent_or_step="HumanTA",
                            target_id=qa.question_id,
                            action="Approved student help desk response",
                            status="APPROVED",
                            details="Reply approved for student.",
                        )
                    ]
                )
                st.rerun()

with tab5:
    st.subheader("System Execution & Failure-Catching Audit Trail")
    logs = load_run_logs()
    st.dataframe(logs, use_container_width=True)
