# CS201 Submission Desk — Agentic TA & Blind Grading System

An agentic workflow built on a self-hosted local model (`qwen2.5:3b` via Ollama) that turns unstructured multi-channel student submissions into audited, rubric-graded records with human-in-the-loop approval.

## Quickstart (3 Commands on a Fresh Laptop)

1. **Pull the local model** (requires [Ollama](https://ollama.com)):
   ```bash
   ollama pull qwen2.5:3b
   ```

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the evaluation & launch the Human-in-the-Loop dashboard**:
   ```bash
   python eval.py && python -m streamlit run app.py
   ```

## Architecture & Deliverables
- `SYSTEM_DESIGN.md`: 1-page architecture flowchart showing ingestion, deterministic rules, structural blind marking, and human approval queues.
- `EVALUATION.md`: 10-case automated evaluation suite covering roll normalization, TA extension overrides, resubmission versioning, similarity flags, and Q&A escalation.
- `src/schemas.py`: Strongly typed Pydantic v2 models (`SubmissionVersion`, `Evidence`, `BlindGradingPayload`, `DraftScore`, `SimilarityFlag`, `AnswerDraft`, `RunLogEntry`).
- `src/ingestion.py`: Deterministic parsing (`.pdf`, `.docx`, `.txt`, `.py`, `.jpg`), roll-number alias resolution, deadline math, word-count checks, and TF-IDF cosine similarity.
- `src/agents.py`: Local `qwen2.5:3b` agents (`BlindGraderAgent`, `FeedbackAgent`, `StudentHelpAgent`) with JSON schema enforcement, confidence normalization, retry logging, and verbatim quote verification.
- `app.py`: Streamlit Human-in-the-Loop review dashboard.
