from __future__ import annotations
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Optional
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas import (
    Assignment,
    Evidence,
    RubricCriterion,
    SimilarityFlag,
    Student,
    StudentQuestion,
    SubmissionState,
    SubmissionVersion,
)

DATA_ROOT = Path("data/Submission_Desk_Data_Pack")
DEADLINE_IST = datetime(2026, 11, 27, 23, 59, 0)
PRIYA_EXTENDED_DEADLINE_IST = datetime(2026, 11, 30, 23, 59, 0)


def read_any_submission_file(file_path: Path) -> tuple[str, bool]:
    """
    Extracts text from .pdf, .docx, .txt, .py.
    For .jpg/.png handwritten photos, returns a placeholder and flags needs_manual_ocr=True.
    """
    if not file_path.exists():
        return f"[MISSING FILE: {file_path.name}]", True

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        return text, False
    elif ext == ".docx":
        doc = Document(str(file_path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
        return text, False
    elif ext in {".txt", ".py", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="replace").strip(), False
    elif ext in {".jpg", ".jpeg", ".png"}:
        return (
            f"[HANDWRITTEN IMAGE ATTACHED: {file_path.name} — requires visual/TA inspection for Q1 & Q4 per Rule 3.4]",
            True,
        )
    return f"[UNSUPPORTED FORMAT: {file_path.name}]", True


def normalize_roll(raw: str) -> str:
    """Normalizes 'CSE/22/007', 'cse/22/7', '22CSE007', 'cse22007' -> 'cse227'."""
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", raw).lower()
    m1 = re.match(r"^([a-z]+)(\d{2})0*(\d+)$", cleaned)
    if m1:
        return f"{m1.group(1)}{m1.group(2)}{int(m1.group(3))}"
    m2 = re.match(r"^(\d{2})([a-z]+)0*(\d+)$", cleaned)
    if m2:
        return f"{m2.group(2)}{m2.group(1)}{int(m2.group(3))}"
    return cleaned


def load_students() -> list[Student]:
    students: list[Student] = []
    with open(DATA_ROOT / "class_list.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            roll = row["roll_no"].strip()
            ext_deadline = (
                PRIYA_EXTENDED_DEADLINE_IST if roll == "CSE/22/021" else None
            )
            students.append(
                Student(
                    student_id=roll,
                    full_name=row["name"].strip(),
                    official_email=row["college_email"].strip().lower(),
                    aliases=[roll],
                    extended_deadline=ext_deadline,
                )
            )
    return students


def load_assignment_and_rubric() -> Assignment:
    criteria_map: dict[str, dict] = {}
    with open(DATA_ROOT / "course" / "rubric.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row["question"].strip()
            if qid not in criteria_map:
                criteria_map[qid] = {
                    "max_marks": float(row["max_marks"]),
                    "lines": [],
                }
            criteria_map[qid]["lines"].append(
                f"{row['band']} ({row['marks_range']}): {row['descriptor']}"
            )

    prompts = {
        "Q1": "Compare arrays and singly linked lists on front insert, index access, and memory use, with one situation each (max 200 words).",
        "Q2": "Write reverse_list(head) in Python 3 to reverse a singly linked list in place with >=2 test cases including an empty list.",
        "Q3": "Write is_balanced(s) in Python 3 using a stack for (), [], {} with >=3 test cases including unbalanced.",
        "Q4": "State time and space complexity of your is_balanced function with a one-line justification each, plus one real-world use of a stack.",
    }

    criteria = [
        RubricCriterion(
            question_id=qid,
            question_prompt=prompts.get(qid, qid),
            max_marks=info["max_marks"],
            grading_guidelines=" | ".join(info["lines"]),
        )
        for qid, info in criteria_map.items()
    ]

    return Assignment(
        assignment_id="CS201-A3",
        title="CS201 Data Structures — Assignment 3: Linked Lists and Stacks",
        deadline=DEADLINE_IST,
        word_limit=200,
        criteria=criteria,
    )


def load_student_questions() -> list[StudentQuestion]:
    questions: list[StudentQuestion] = []
    with open(DATA_ROOT / "student_questions.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            questions.append(
                StudentQuestion(
                    question_id=row["question_id"].strip(),
                    student_identifier=row["asked_by"].strip(),
                    question_text=row["question"].strip(),
                )
            )
    return questions


def load_course_knowledge_base() -> str:
    notes = (DATA_ROOT / "course" / "course_notes_unit3.md").read_text(encoding="utf-8")
    rules = (DATA_ROOT / "course" / "course_rules.md").read_text(encoding="utf-8")
    brief = (DATA_ROOT / "course" / "assignment_3_brief.md").read_text(encoding="utf-8")
    return f"=== ASSIGNMENT BRIEF ===\n{brief}\n\n=== COURSE RULES ===\n{rules}\n\n=== COURSE NOTES UNIT 3 ===\n{notes}"


def resolve_student(
    email: Optional[str],
    roll_entered: Optional[str],
    name_entered: Optional[str],
    extracted_text: str,
    source_file: str,
    students: list[Student],
) -> tuple[Optional[str], float, list[Evidence]]:
    evidence: list[Evidence] = []

    # 1. Match by official college email
    if email:
        em = email.strip().lower()
        for s in students:
            if s.official_email == em:
                evidence.append(
                    Evidence(
                        field_name="student_id",
                        extracted_value=s.student_id,
                        source_file=source_file,
                        source_quote=f"Email: {email}",
                        confidence=1.0,
                        method="deterministic_rule:official_email",
                    )
                )
                return s.student_id, 1.0, evidence

    # 2. Match by normalized roll number (from metadata or document header)
    candidates = [roll_entered or ""] + re.findall(
        r"\b(?:\d{2}[/-]?[a-zA-Z]{2,4}[/-]?\d{1,4}|[a-zA-Z]{2,4}[/-]?\d{2}[/-]?\d{1,4})\b",
        extracted_text[:400],
    )
    for cand in candidates:
        if not cand.strip():
            continue
        norm_c = normalize_roll(cand)
        for s in students:
            if normalize_roll(s.student_id) == norm_c:
                evidence.append(
                    Evidence(
                        field_name="student_id",
                        extracted_value=s.student_id,
                        source_file=source_file,
                        source_quote=f"Roll token: {cand}",
                        confidence=0.95,
                        method="deterministic_rule:normalized_roll",
                    )
                )
                return s.student_id, 0.95, evidence

    # 3. Name matching (checks for ambiguity, e.g., two students named Tanvi!)
    if name_entered:
        matches = [
            s
            for s in students
            if name_entered.strip().lower() in s.full_name.lower()
        ]
        if len(matches) == 1:
            s = matches[0]
            evidence.append(
                Evidence(
                    field_name="student_id",
                    extracted_value=s.student_id,
                    source_file=source_file,
                    source_quote=f"Unique name match: {name_entered}",
                    confidence=0.90,
                    method="deterministic_rule:unique_name",
                )
            )
            return s.student_id, 0.90, evidence
        elif len(matches) > 1:
            names = ", ".join(f"{m.full_name} ({m.student_id})" for m in matches)
            evidence.append(
                Evidence(
                    field_name="student_id",
                    extracted_value="AMBIGUOUS",
                    source_file=source_file,
                    source_quote=f"Multiple roster matches for '{name_entered}': {names}",
                    confidence=0.40,
                    method="deterministic_rule:ambiguous_name_escalated",
                )
            )
            return None, 0.40, evidence

    return None, 0.0, evidence


def split_questions(raw_text: str) -> tuple[dict[str, str], list[str]]:
    """Splits text into Q1..Q4 answers and detects skipped questions."""
    answered = {"Q1": "", "Q2": "", "Q3": "", "Q4": ""}
    pattern = re.compile(
        r"(?:^|\n)\s*(?:#+\s*|\*\*\s*)?(?:Question|Q|Ans(?:wer)?)\s*([1-4])\s*[:\.\-\)\]]*\s*",
        re.IGNORECASE,
    )
    matches = list(pattern.finditer(raw_text))
    for i, m in enumerate(matches):
        qid = f"Q{m.group(1)}"
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        answered[qid] = raw_text[start:end].strip()

    missing = [qid for qid, ans in answered.items() if len(ans.strip()) < 15]
    return answered, missing


def calculate_deadline_status(
    received_at: datetime, student: Optional[Student], source_file: str
) -> tuple[bool, int, bool, list[Evidence]]:
    deadline = DEADLINE_IST
    ext_applied = False
    ev: list[Evidence] = []

    if student and student.extended_deadline:
        deadline = student.extended_deadline
        ext_applied = True
        ev.append(
            Evidence(
                field_name="extension_applied",
                extracted_value="True",
                source_file="messages/M2_ta_note_extension.txt",
                source_quote=f"TA Ritam Bose granted {student.student_id} extension until 2026-11-30 23:59 IST",
                confidence=1.0,
                method="deterministic_rule:ta_extension",
            )
        )

    diff_sec = (received_at - deadline).total_seconds()
    is_late = diff_sec > 0
    late_mins = int(diff_sec // 60) if is_late else 0

    ev.append(
        Evidence(
            field_name="is_late",
            extracted_value=f"{is_late} ({late_mins} mins late)" if is_late else "False (On time)",
            source_file=source_file,
            source_quote=f"Submitted {received_at.strftime('%Y-%m-%d %H:%M')} vs deadline {deadline.strftime('%Y-%m-%d %H:%M')}",
            confidence=1.0,
            method="deterministic_rule:timestamp_check",
        )
    )
    return is_late, late_mins, ext_applied, ev


def ingest_all_submissions(
    students: list[Student],
) -> tuple[list[SubmissionVersion], list[SimilarityFlag]]:
    """
    Ingests all 13 submission records (11 portal + 1 email + 1 WhatsApp),
    assigns version numbers, links students, checks deadlines/word counts,
    and runs pairwise TF-IDF similarity detection.
    """
    raw_records: list[dict] = []

    # A. Load 11 portal rows
    with open(DATA_ROOT / "portal_export.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            file_names = [fn.strip() for fn in row["files"].split(";") if fn.strip()]
            combined_text_parts = []
            has_handwritten = False
            for fn in file_names:
                txt, is_img = read_any_submission_file(
                    DATA_ROOT / "submissions" / "portal" / fn
                )
                if is_img:
                    has_handwritten = True
                combined_text_parts.append(f"--- File: {fn} ---\n{txt}")

            raw_records.append(
                {
                    "submission_id": row["submission_id"].strip(),
                    "channel": "portal",
                    "received_at": datetime.strptime(
                        row["submitted_at_ist"].strip(), "%Y-%m-%d %H:%M:%S"
                    ),
                    "email": row["portal_login_email"].strip(),
                    "roll_entered": row["roll_entered"].strip(),
                    "name_entered": row["name_entered"].strip(),
                    "files": file_names,
                    "text": "\n\n".join(combined_text_parts),
                    "source_meta": "portal_export.csv",
                    "has_handwritten": has_handwritten,
                    "channel_warning": None,
                }
            )

    # B. Load Email Attachment submission (M3_email_portal_down_submission.txt)
    email_file = DATA_ROOT / "submissions" / "email_attachments" / "Assgn3_22CSE09.pdf"
    email_txt, _ = read_any_submission_file(email_file)
    raw_records.append(
        {
            "submission_id": "E-4001",
            "channel": "email",
            "received_at": datetime(2026, 11, 27, 23, 41, 0),
            "email": "rahul.saha.2004@gmail.com",
            "roll_entered": "22CSE09",
            "name_entered": "Rahul S",
            "files": ["Assgn3_22CSE09.pdf"],
            "text": email_txt,
            "source_meta": "messages/M3_email_portal_down_submission.txt",
            "has_handwritten": False,
            "channel_warning": "Accepted via email per Rule 1.2 (portal Error 500 before deadline).",
        }
    )

    # C. Load WhatsApp Drive Link submission (M5_whatsapp_group_export.txt)
    wa_file = DATA_ROOT / "submissions" / "whatsapp_drive_link" / "Assignment 3.pdf"
    wa_txt, _ = read_any_submission_file(wa_file)
    raw_records.append(
        {
            "submission_id": "W-5001",
            "channel": "whatsapp_drive",
            "received_at": datetime(2026, 11, 27, 22, 47, 0),
            "email": None,
            "roll_entered": None,
            "name_entered": "Tanvi",
            "files": ["Assignment 3.pdf"],
            "text": wa_txt,
            "source_meta": "messages/M5_whatsapp_group_export.txt",
            "has_handwritten": False,
            "channel_warning": "Rule 1.3 violation: WhatsApp/Drive links are NOT accepted channels; professor decides case by case.",
        }
    )

    # Sort chronologically so resubmissions get version 1, 2... in order
    raw_records.sort(key=lambda r: r["received_at"])

    student_map = {s.student_id: s for s in students}
    version_tracker: dict[str, int] = {}
    processed: list[SubmissionVersion] = []

    for rec in raw_records:
        sid, conf, ev_list = resolve_student(
            email=rec["email"],
            roll_entered=rec["roll_entered"],
            name_entered=rec["name_entered"],
            extracted_text=rec["text"],
            source_file=rec["source_meta"],
            students=students,
        )

        student_obj = student_map.get(sid) if sid else None
        is_late, late_mins, ext_applied, dl_ev = calculate_deadline_status(
            rec["received_at"], student_obj, rec["source_meta"]
        )
        ev_list.extend(dl_ev)

        if rec["channel_warning"]:
            ev_list.append(
                Evidence(
                    field_name="channel_policy",
                    extracted_value=rec["channel"],
                    source_file=rec["source_meta"],
                    source_quote=rec["channel_warning"],
                    confidence=1.0,
                    method="deterministic_rule:channel_policy",
                )
            )

        answered, missing = split_questions(rec["text"])

        # Deterministic word count check for Q1 (Rule 3.3: max 200 words)
        q1_words = len(answered["Q1"].split())
        if q1_words > 200:
            ev_list.append(
                Evidence(
                    field_name="q1_word_limit_penalty",
                    extracted_value=f"{q1_words} words (>200 limit -> -3 marks)",
                    source_file=rec["files"][0],
                    source_quote=f"Q1 word count = {q1_words} words (Rule 3.3)",
                    confidence=1.0,
                    method="deterministic_rule:word_count",
                )
            )

        # Version numbering per student
        if sid:
            version_tracker[sid] = version_tracker.get(sid, 0) + 1
            ver_num = version_tracker[sid]
        else:
            ver_num = 1

        # Initial queue routing state
        if sid is None or conf < 0.85:
            state = SubmissionState.NEEDS_MATCHING
        elif rec["has_handwritten"] or rec["channel"] == "whatsapp_drive":
            state = SubmissionState.NEEDS_PROF_CHECK
        else:
            state = SubmissionState.READY_TO_ASSESS

        processed.append(
            SubmissionVersion(
                version_number=ver_num,
                submission_id=rec["submission_id"],
                student_id=sid,
                student_match_confidence=conf,
                raw_files=rec["files"],
                extracted_text=rec["text"],
                received_at=rec["received_at"],
                is_late=is_late,
                late_by_minutes=late_mins,
                extension_applied=ext_applied,
                answered_questions=answered,
                missing_questions=missing,
                state=state,
                evidence_log=ev_list,
            )
        )

    # Mark older versions as superseded if a student resubmitted
    latest_by_student: dict[str, int] = {}
    for sub in processed:
        if sub.student_id:
            latest_by_student[sub.student_id] = max(
                latest_by_student.get(sub.student_id, 0), sub.version_number
            )

    # Pairwise TF-IDF cosine similarity across latest versions
    latest_subs = [
        s
        for s in processed
        if not s.student_id or s.version_number == latest_by_student[s.student_id]
    ]
    sim_flags: list[SimilarityFlag] = []
    if len(latest_subs) >= 2:
        corpus = [s.extracted_text for s in latest_subs]
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 3))
        mat = vec.fit_transform(corpus)
        sims = cosine_similarity(mat)
        flag_idx = 1
        for i in range(len(latest_subs)):
            for j in range(i + 1, len(latest_subs)):
                score = float(sims[i, j])
                if score >= 0.35:
                    a, b = latest_subs[i], latest_subs[j]
                    sim_flags.append(
                        SimilarityFlag(
                            flag_id=f"SIM-{flag_idx:03d}",
                            submission_a_id=f"{a.submission_id} ({a.student_id or 'Unmatched'})",
                            submission_b_id=f"{b.submission_id} ({b.student_id or 'Unmatched'})",
                            similarity_score=round(score, 3),
                            matching_passage_a=a.extracted_text[:400].strip(),
                            matching_passage_b=b.extracted_text[:400].strip(),
                        )
                    )
                    flag_idx += 1

    return processed, sim_flags


