# Evaluation Table — Submission Desk (CS201 Assignment 3)

| Test ID | Test Case Description | System Output | Result |
| :--- | :--- | :--- | :--- |
| TC01 | Roll alias normalization ('22CSE09' via email) | CSE/22/009 | **PASS** |
| TC02 | TA extension override (Priya Mondal P-3011) | late=False, ext=True | **PASS** |
| TC03 | Unapproved extension request stays Late (Kunal P-3010) | late=True, ext=False | **PASS** |
| TC04 | Resubmission versioning & late check (Meghna v2) | v2, late=True | **PASS** |
| TC05 | Ambiguous name 'Tanvi' without roll routed to TA | id=None, conf=0.4 | **PASS** |
| TC06 | Handwritten JPG submission flagged for Prof check | needs_prof_check | **PASS** |
| TC07 | Side-by-side similarity flag detection | P-3001 (CSE/22/003) vs P-3002 (CSE/22/005) (0.40) | **PASS** |
| TC08 | Blind 4-question rubric grading & quote verification | 4 Qs graded | **PASS** |
| TC09 | Help Desk answers Q1 word limit from rules | mentions 200=True, esc=False | **PASS** |
| TC10 | Help Desk escalates out-of-notes question (SQ6) to TA | escalate_to_ta=True | **PASS** |

**Overall Score:** 10 / 10 (100%)