"""Validate SUBMISSION.md conforms to the Yubi specification."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_PATH = ROOT / "SUBMISSION.md"

REQUIRED_HEADERS = (
    "Submission Header:",
    "Candidate Name:",
    "Institution & Roll Identifier:",
    "GitHub Repository Link:",
    "Target Commit Hash:",
)

REQUIRED_SECTIONS = (
    "1. Problem Definition",
    "2. Solution Approach with usecase",
    "3. User Interface Design wherever applicable",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log (Mandatory)",
)


def test_submission_md_exists_and_under_word_limit() -> None:
    text = SUBMISSION_PATH.read_text(encoding="utf-8")
    words = re.findall(r"\S+", text)
    assert len(words) <= 800, f"SUBMISSION.md has {len(words)} words (max 800)"


def test_submission_md_headers_and_sections_in_order() -> None:
    text = SUBMISSION_PATH.read_text(encoding="utf-8")
    for header in REQUIRED_HEADERS:
        assert header in text, f"Missing required header field: {header}"

    positions = []
    for heading in REQUIRED_SECTIONS:
        idx = text.find(heading)
        assert idx != -1, f"Missing required section heading: {heading}"
        positions.append(idx)
    assert positions == sorted(positions), "Required sections are out of order"


def test_submission_md_has_no_placeholders() -> None:
    text = SUBMISSION_PATH.read_text(encoding="utf-8")
    for token in (
        "[Full Name]",
        "[College Name",
        "[URL]",
        "[Exact 7-to-40",
        "To be completed",
    ):
        assert token not in text, f"Unresolved placeholder found: {token}"
    match = re.search(r"^Target Commit Hash:\s*([0-9a-f]{7,40})\b", text, flags=re.MULTILINE)
    assert match is not None, "Target Commit Hash must be a valid 7-to-40 hex SHA"
