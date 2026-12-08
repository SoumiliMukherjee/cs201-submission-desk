from pathlib import Path
from src.database import load_all_qa_drafts, load_all_similarity_flags, load_all_submissions, load_scores_for_submission
from src.ingestion import load_students, resolve_student
from src.schemas import SubmissionState


def generate_eval_from_db():
    subs = {s.submission_id: s for s in load_all_submissions()}
    sim_flags = load_all_similarity_flags()
    qa_map = {q["qa_obj"].question_id: q["qa_obj"] for q in load_all_qa_drafts()}

    test_cases = []

    e4001 = subs.get("E-4001")
    ok1 = e4001 is not None and e4001.student_id == "CSE/22/009"
    test_cases.append(("TC01", "Roll alias normalization ('22CSE09' via email)", e4001.student_id if e4001 else "None", "PASS" if ok1 else "FAIL"))

    p3011 = subs.get("P-3011")
    ok2 = p3011 is not None and p3011.extension_applied and not p3011.is_late
    test_cases.append(("TC02", "TA extension override (Priya Mondal P-3011)", f"late={p3011.is_late}, ext={p3011.extension_applied}", "PASS" if ok2 else "FAIL"))

    p3010 = subs.get("P-3010")
    ok3 = p3010 is not None and p3010.is_late and not p3010.extension_applied
    test_cases.append(("TC03", "Unapproved extension request stays Late (Kunal P-3010)", f"late={p3010.is_late}, ext={p3010.extension_applied}", "PASS" if ok3 else "FAIL"))

    p3009 = subs.get("P-3009")
    ok4 = p3009 is not None and p3009.version_number == 2 and p3009.is_late
    test_cases.append(("TC04", "Resubmission versioning & late check (Meghna v2)", f"v{p3009.version_number}, late={p3009.is_late}", "PASS" if ok4 else "FAIL"))

    sid_amb, conf_amb, _ = resolve_student(None, None, "Tanvi", "", "whatsapp_msg", load_students())
    ok5 = sid_amb is None and conf_amb < 0.85
    test_cases.append(("TC05", "Ambiguous name 'Tanvi' without roll routed to TA", f"id={sid_amb}, conf={conf_amb}", "PASS" if ok5 else "FAIL"))

    p3002 = subs.get("P-3002")
    ok6 = p3002 is not None and p3002.state == SubmissionState.NEEDS_PROF_CHECK
    test_cases.append(("TC06", "Handwritten JPG submission flagged for Prof check", p3002.state.value, "PASS" if ok6 else "FAIL"))

    ok7 = len(sim_flags) >= 1
    pair_str = f"{sim_flags[0].submission_a_id} vs {sim_flags[0].submission_b_id} ({sim_flags[0].similarity_score:.2f})" if ok7 else "None"
    test_cases.append(("TC07", "Side-by-side similarity flag detection", pair_str, "PASS" if ok7 else "FAIL"))

    p3001_scores = load_scores_for_submission("P-3001", 1)
    ok8 = len(p3001_scores) == 4 and any(s["score_obj"].quote_verified_in_text for s in p3001_scores)
    test_cases.append(("TC08", "Blind 4-question rubric grading & quote verification", f"{len(p3001_scores)} Qs graded", "PASS" if ok8 else "FAIL"))

    sq1 = qa_map.get("SQ1")
    ok9 = sq1 is not None and "200" in sq1.drafted_answer and not sq1.escalate_to_ta
    test_cases.append(("TC09", "Help Desk answers Q1 word limit from rules", f"mentions 200={'200' in sq1.drafted_answer}, esc={sq1.escalate_to_ta}", "PASS" if ok9 else "FAIL"))

    sq6 = qa_map.get("SQ6")
    ok10 = sq6 is not None and sq6.escalate_to_ta
    test_cases.append(("TC10", "Help Desk escalates out-of-notes question (SQ6) to TA", f"escalate_to_ta={sq6.escalate_to_ta}", "PASS" if ok10 else "FAIL"))

    passed = sum(1 for tc in test_cases if tc[3] == "PASS")
    total = len(test_cases)
    score_pct = (passed / total) * 100

    lines = [
        "# Evaluation Table — Submission Desk (CS201 Assignment 3)",
        "",
        "| Test ID | Test Case Description | System Output | Result |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for tid, desc, out, res in test_cases:
        lines.append(f"| {tid} | {desc} | {out} | **{res}** |")
    lines.append("")
    lines.append(f"**Overall Score:** {passed} / {total} ({score_pct:.0f}%)")

    report = "\n".join(lines)
    Path("EVALUATION.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    generate_eval_from_db()
