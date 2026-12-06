"""Sample tests: they fail until you write assistant/qa.py. They ask the questions in data/sample_qa.json (made by
data/generate.py from YOUR handbook). Add your own tests next to these, and build your own set of 20+ questions for
RESEARCH.md: we read them."""
import json
import re
from decimal import Decimal
from pathlib import Path

import pytest

import assistant.qa as qa_module
from assistant import answer
from assistant.qa import (
    HandbookSection,
    RetrievedSection,
    handbook_path,
    load_handbook,
    parse_sections,
    retrieve_sections,
)

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_qa.json"
if not SAMPLES.exists():
    pytest.exit("run  python data/generate.py --me <your email>  first", returncode=1)


def simple(text: str) -> str:
    """'₹1,500' -> '1500', lower case, single spaces."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


@pytest.mark.parametrize("item", json.loads(SAMPLES.read_text(encoding="utf-8")), ids=lambda x: x["question"][:40])
def test_sample_question(item):
    got = answer(item["question"])
    assert set(got) == {"answer", "section"}
    if item["section"] is None:
        assert got["section"] is None and "ask hr" in simple(got["answer"])
        return
    number = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
    assert number and number.group(1) == item["section"], f"section {got['section']!r}, want {item['section']}"
    for fact in item["must_include"]:
        assert re.search(rf"\b{re.escape(fact)}\b", simple(got["answer"])), f"{fact!r} not in {got['answer']!r}"


def _current_section(title: str) -> HandbookSection:
    return next(
        section
        for section in parse_sections(load_handbook())
        if section.title.casefold() == title.casefold()
    )


def _annual_entitlement_days(section: HandbookSection) -> str:
    match = re.search(
        r"(?:gets|receive(?:s)?)\s+(\d+(?:\.\d+)?)\s+days?",
        section.content,
        re.IGNORECASE,
    )
    assert match, f"Annual entitlement value missing from {section.number}"
    return match.group(1)


def _markdown_table(section: HandbookSection) -> tuple[list[str], list[list[str]]]:
    table_lines = []
    for line in section.content.splitlines():
        if line.strip().startswith("|"):
            table_lines.append(line)
        elif table_lines:
            break
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in table_lines
    ]
    assert len(rows) >= 3, f"Expected a table in {section.number}"
    return rows[0], rows[2:]


def _amount(value: str) -> Decimal:
    match = re.search(r"\d[\d,]*(?:\.\d+)?", value)
    assert match, f"No numeric value found in {value!r}"
    return Decimal(match.group(0).replace(",", ""))


def _formatted_amount(value: Decimal) -> str:
    return format(value.normalize(), ",f")


def test_annual_earned_leave_uses_entitlement_not_prorated_example():
    section = _current_section("Earned leave")
    expected_days = _annual_entitlement_days(section)

    got = answer("How many earned leave days do employees receive per year?")

    assert got["section"] == section.number
    assert expected_days in simple(got["answer"])


def test_multiple_annual_leave_categories_are_both_answered():
    casual = _current_section("Casual leave")
    earned = _current_section("Earned leave")

    got = answer("How many casual and earned leave days do employees receive per year?")

    assert got["section"] == casual.number
    assert _annual_entitlement_days(casual) in simple(got["answer"])
    assert _annual_entitlement_days(earned) in simple(got["answer"])


def test_unknown_notice_status_requests_clarification():
    section = _current_section("Notice period")
    headers, rows = _markdown_table(section)
    status_column = headers.index("Status")

    got = answer("What is my notice period?")

    assert got["section"] == section.number
    assert "depends on your employment status" in got["answer"].casefold()
    assert "?" in got["answer"]
    for row in rows:
        status = row[status_column]
        assert status.casefold() in got["answer"].casefold()


def test_ambiguous_leave_question_clarifies_without_retrieval_match():
    got = answer("What leave can I take?")

    assert got["section"] is None
    assert "which type of leave" in got["answer"].casefold()


def test_multipart_answer_discloses_unsupported_part():
    section = _current_section("Casual leave")
    entitlement_days = _annual_entitlement_days(section)

    got = answer(
        "How many casual leaves do I get, and is there a free bus from the railway station?"
    )

    assert got["section"] == section.number
    assert entitlement_days in simple(got["answer"])
    assert "does not cover every part" in got["answer"].casefold()
    assert "ask hr" in got["answer"].casefold()


def test_superseded_policy_query_labels_answer_as_current():
    section = _current_section("Hybrid work policy")
    current_days = re.search(
        r"\bup to\s+(\d+(?:\.\d+)?)\s+days?\s+a week\b",
        section.content,
        re.IGNORECASE,
    )
    assert current_days

    got = answer(
        "Under the superseded work from home policy, how many days could I work remotely?"
    )

    assert got["section"] == section.number
    assert got["answer"].casefold().startswith("under the current policy")
    assert current_days.group(1) in simple(got["answer"])


@pytest.mark.parametrize(
    "question",
    [
        "What is the deductible for my parents' health insurance?",
        "Are my parents' pre-existing conditions covered?",
        "Does parents insurance cover all medical expenses?",
    ],
)
def test_unstated_insurance_details_are_referred_to_hr(question):
    got = answer(question)

    assert got["section"] is None
    assert "ask hr" in got["answer"].casefold()


def test_taxi_reimbursement_uses_its_matching_policy_line():
    section = _current_section("Local travel and your own vehicle")

    got = answer("How much can I claim for taxi travel?")

    assert got["section"] == section.number
    assert "actual fare" in got["answer"].casefold()
    assert "receipt" in got["answer"].casefold()


def test_default_handbook_path_is_independent_of_working_directory(monkeypatch, tmp_path):
    expected_path = Path(__file__).resolve().parents[1] / "data" / "handbook.md"
    monkeypatch.delenv("HANDBOOK_PATH", raising=False)
    monkeypatch.chdir(tmp_path)

    assert handbook_path().resolve() == expected_path.resolve()
    assert load_handbook() == expected_path.read_text(encoding="utf-8")


def test_handbook_override_is_read_dynamically(monkeypatch, tmp_path):
    handbook = tmp_path / "custom-handbook.md"
    content = "## 2 Example\n\n### 2.1 Policy\nA unique test policy.\n"
    handbook.write_text(content, encoding="utf-8")
    monkeypatch.setenv("HANDBOOK_PATH", str(handbook))

    assert load_handbook() == content


def test_missing_handbook_raises_file_not_found(monkeypatch, tmp_path):
    monkeypatch.setenv("HANDBOOK_PATH", str(tmp_path / "missing.md"))

    with pytest.raises(FileNotFoundError):
        load_handbook()


def test_empty_handbook_is_safe(monkeypatch, tmp_path):
    handbook = tmp_path / "empty.md"
    handbook.write_text("", encoding="utf-8")
    monkeypatch.setenv("HANDBOOK_PATH", str(handbook))

    assert load_handbook() == ""
    assert parse_sections(load_handbook()) == []
    assert answer("How many leave days do I get?")["section"] is None


def test_section_parser_preserves_subsections_and_excludes_appendix():
    handbook = """\
## 2 Travel
Chapter text.
### 2.1 Domestic
Domestic policy.
### 2.2 International
International policy.
## Appendix A: Superseded
### A.1 Old policy
Do not include this.
"""

    sections = parse_sections(handbook)

    assert [(section.number, section.title) for section in sections] == [
        ("2", "Travel"),
        ("2.1", "Domestic"),
        ("2.2", "International"),
    ]
    assert "Domestic policy." in sections[1].content


def test_retrieval_handles_exact_alternate_and_explicit_section_queries():
    casual = _current_section("Casual leave")
    questions = (
        "How many casual leaves do I get in a year?",
        "What is my yearly CL entitlement?",
    )

    for question in questions:
        results = retrieve_sections(question)
        assert results
        assert results[0].number == casual.number

    explicit = retrieve_sections(f"Explain section {casual.number}")
    assert explicit
    assert explicit[0].number == casual.number


def test_retrieval_is_deterministic_and_handles_empty_or_unsupported_queries():
    question = "How many casual leaves do I get in a year?"
    results = retrieve_sections(question)

    assert results == retrieve_sections(question)
    assert retrieve_sections(question, top_k=1) == results[:1]
    assert retrieve_sections("") == []
    assert retrieve_sections("   ") == []
    assert retrieve_sections("What is the weather tomorrow?") == []


def test_dynamic_handbook_value_and_section_number_are_used(monkeypatch, tmp_path):
    handbook = tmp_path / "generated-handbook.md"
    content = """\
## 1 General information
General workplace information.
## 2.4 Casual leave
All employees receive 6 days of casual leave annually.
## 3 Workplace
Workplace information.
## 4 Benefits
Benefits information.
## 5 Safety
Safety information.
## 6 Administration
Administrative information.
"""
    handbook.write_text(content, encoding="utf-8")
    monkeypatch.setenv("HANDBOOK_PATH", str(handbook))
    section = next(
        section for section in parse_sections(load_handbook())
        if section.title == "Casual leave"
    )
    expected_days = _annual_entitlement_days(section)

    got = answer("How many casual leaves do employees receive annually?")

    assert got["section"] == section.number
    assert got["section"] == "2.4"
    assert expected_days in simple(got["answer"])


def test_leave_balance_refers_to_portal_not_a_personal_amount():
    section = _current_section("The leave year")

    got = answer("What is my current leave balance?")

    assert got["section"] == section.number
    assert "HR portal" in got["answer"]
    assert "balance" in got["answer"].casefold()


def test_hotel_query_without_grade_asks_for_grade():
    section = _current_section("Domestic travel allowances")

    got = answer("What is the hotel limit?")

    assert got["section"] == section.number
    assert "which grade" in got["answer"].casefold()


def test_grade_specific_hotel_limit_uses_handbook_table():
    section = _current_section("Domestic travel allowances")
    headers, rows = _markdown_table(section)
    grade_column = headers.index("Grade")
    limit_column = headers.index("Hotel limit per night")
    grade = rows[0][grade_column]
    expected_limit = simple(rows[0][limit_column])

    got = answer(f"What is the hotel limit per night for grade {grade} in India?")

    assert got["section"] == section.number
    assert expected_limit in simple(got["answer"])


def test_city_uplift_and_day_trip_allowance_are_derived_from_handbook():
    section = _current_section("Domestic travel allowances")
    headers, rows = _markdown_table(section)
    grade_column = headers.index("Grade")
    allowance_column = headers.index("Daily allowance")
    hotel_column = headers.index("Hotel limit per night")
    grade = rows[0][grade_column]

    city_rule = re.search(
        r"In\s+(.+?),\s+the hotel limits above are\s+(\d+(?:\.\d+)?)%\s+higher",
        section.content,
        re.IGNORECASE,
    )
    assert city_rule
    city = re.split(r",\s*|\s+and\s+", city_rule.group(1))[0]
    expected_hotel = _amount(rows[0][hotel_column]) * (
        Decimal(1) + Decimal(city_rule.group(2)) / Decimal(100)
    )
    hotel_answer = answer(f"What is the hotel limit for grade {grade} in {city}?")
    assert hotel_answer["section"] == section.number
    assert simple(_formatted_amount(expected_hotel)) in simple(hotel_answer["answer"])

    expected_day_trip = _amount(rows[0][allowance_column]) / Decimal(2)
    day_trip_answer = answer(
        f"What is the daily allowance for grade {grade} on a day trip?"
    )
    assert day_trip_answer["section"] == section.number
    assert simple(_formatted_amount(expected_day_trip)) in simple(day_trip_answer["answer"])


def test_international_hotel_limit_is_not_assumed_from_domestic_table():
    got = answer("What is the international hotel limit for grade G2?")

    assert got["section"] is None
    assert "ask hr" in got["answer"].casefold()


def test_grade_specific_notice_period_uses_table_value():
    section = _current_section("Notice period")
    headers, rows = _markdown_table(section)
    status_column = headers.index("Status")
    period_column = headers.index("Notice period")
    confirmed_row = next(row for row in rows if " to " in row[status_column])
    grade_range = re.search(
        r"\b([A-Z]\d+)\s+to\s+([A-Z]\d+)\b",
        confirmed_row[status_column],
    )
    assert grade_range
    grade = grade_range.group(1)

    got = answer(f"What is the notice period for a {grade} employee?")

    assert got["section"] == section.number
    assert simple(confirmed_row[period_column]) in simple(got["answer"])


def test_earned_leave_probation_exception_is_included():
    section = _current_section("Earned leave")

    got = answer("Can I take earned leave during probation?")

    assert got["section"] == section.number
    assert "probation" in got["answer"].casefold()
    assert "medical emergency" in got["answer"].casefold()
    assert "may allow" in got["answer"].casefold()


@pytest.mark.parametrize("question", [None, 42, [], {}, "", "   "])
def test_invalid_or_empty_questions_return_safe_contract(question):
    got = answer(question)

    assert set(got) == {"answer", "section"}
    assert isinstance(got["answer"], str)
    assert got["section"] is None
    assert "ask hr" in got["answer"].casefold()


def test_unknown_notice_clarification_uses_table_statuses(monkeypatch):
    section = RetrievedSection(
        number="19.8",
        title="Notice period",
        content="""\
| Status | Notice period |
|---|---|
| Trial employee | 11 days |
| Confirmed staff (grades A1 to A2) | 22 days |
| Senior supervisor (grade B4) | 39 days |
""",
        score=10.0,
    )
    monkeypatch.setattr(qa_module, "retrieve_sections", lambda question: [section])

    got = answer("What is my notice period?")

    assert got["section"] == section.number
    for status in ("Trial employee", "Confirmed staff (grades A1 to A2)", "Senior supervisor (grade B4)"):
        assert status.casefold() in got["answer"].casefold()
