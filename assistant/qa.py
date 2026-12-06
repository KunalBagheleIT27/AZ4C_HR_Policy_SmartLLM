"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from math import log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SECTION_HEADING = re.compile(
    r"^(?P<marks>#{1,6})\s+(?P<number>\d+(?:\.\d+)*)(?:\.)?\s+(?P<title>\S.*?)\s*$"
)
_APPENDIX_A_HEADING = re.compile(r"^#{1,6}\s+Appendix\s+A(?:\s|:|$)", re.IGNORECASE)
_MARKDOWN_HEADING = re.compile(r"^(?P<marks>#{1,6})\s+")
_TOKEN_PATTERN = re.compile(r"[a-z]+\d*|\d+(?:\.\d+)*")
_SECTION_REFERENCE = re.compile(
    r"\b(?:(?:section|sec\.?|chapter)\s*)?(\d+(?:\.\d+)+)\b",
    re.IGNORECASE,
)
_GRADE_REFERENCE = re.compile(r"\b([A-Z]\d+)\b", re.IGNORECASE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

_STOP_WORDS = {
    "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "before", "being", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "give", "has", "have", "he", "her",
    "here", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "please", "section", "should", "so", "than", "that", "the",
    "their",
    "them", "there", "these", "they", "this", "to", "us", "was", "we", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "company", "during", "employee", "employees", "free", "handbook", "long",
    "many", "much", "office", "per", "policy", "receive", "receives", "take",
    "under",
}
_TERM_ALIASES = {
    "accommodation": "hotel",
    "cl": "casual",
    "coverage": "cover",
    "domestically": "domestic",
    "el": "earn",
    "hybrid": "home",
    "internationally": "international",
    "remotely": "home",
    "remote": "home",
    "sl": "sick",
    "wfh": "home",
}
_MIN_RETRIEVAL_SCORE = 3.5
_HR_REFERRAL = "The handbook does not cover this. Please ask HR."


@dataclass(frozen=True)
class HandbookSection:
    """A numbered handbook heading and the content belonging to it."""

    number: str
    title: str
    content: str
    level: int


@dataclass(frozen=True)
class RetrievedSection:
    """A handbook section ranked for a query, with its relevance score."""

    number: str
    title: str
    content: str
    score: float


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def parse_sections(handbook: str) -> list[HandbookSection]:
    """Parse numbered Markdown headings and their content, excluding Appendix A onward."""
    lines = handbook.splitlines()
    headings: list[tuple[int, int, str, str]] = []

    for line_number, line in enumerate(lines):
        if _APPENDIX_A_HEADING.match(line):
            break
        match = _SECTION_HEADING.match(line)
        if match:
            headings.append(
                (
                    line_number,
                    len(match.group("marks")),
                    match.group("number"),
                    match.group("title"),
                )
            )

    sections: list[HandbookSection] = []
    for start, level, number, title in headings:
        end = len(lines)
        for line_number in range(start + 1, len(lines)):
            if _APPENDIX_A_HEADING.match(lines[line_number]):
                end = line_number
                break
            heading_match = _MARKDOWN_HEADING.match(lines[line_number])
            if heading_match and len(heading_match.group("marks")) <= level:
                end = line_number
                break

        content = "\n".join(lines[start + 1:end]).strip()
        sections.append(HandbookSection(number, title, content, level))

    return sections


def _normalize_term(term: str) -> str:
    term = _TERM_ALIASES.get(term, term)
    if len(term) > 4 and term.endswith("ies"):
        term = term[:-3] + "y"
    elif len(term) > 4 and term.endswith("ing"):
        term = term[:-3]
        if len(term) > 2 and term[-1] == term[-2]:
            term = term[:-1]
    elif len(term) > 3 and term.endswith("ed"):
        term = term[:-2]
    elif len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
        term = term[:-1]
    return term


def _tokenize(text: str) -> list[str]:
    tokens = []
    for token in _TOKEN_PATTERN.findall(text.casefold()):
        if token in _STOP_WORDS:
            continue
        normalized = _normalize_term(token)
        if normalized and normalized not in _STOP_WORDS:
            tokens.append(normalized)
    return tokens


def retrieve_sections(
    question: str,
    sections: list[HandbookSection] | None = None,
    top_k: int = 3,
) -> list[RetrievedSection]:
    """Rank current handbook sections with BM25-style lexical scoring.

    Results include the source section content and are empty when the query has
    no meaningful overlap with the handbook.
    """
    if not isinstance(question, str) or not question.strip() or top_k <= 0:
        return []

    source_sections = parse_sections(load_handbook()) if sections is None else sections
    source_sections = [
        section for section in source_sections
        if not section.number.startswith("A.")
    ]
    if not source_sections:
        return []

    explicit_references = set(_SECTION_REFERENCE.findall(question))
    query_terms = Counter(_tokenize(question))
    for reference in explicit_references:
        query_terms.pop(reference, None)
    if not query_terms and not explicit_references:
        return []

    documents = []
    document_frequency: Counter[str] = Counter()
    for section in source_sections:
        content_terms = _tokenize(section.content)
        title_terms = _tokenize(section.title)
        document_terms = set(content_terms) | set(title_terms)
        document_frequency.update(document_terms)
        documents.append((section, Counter(content_terms), set(title_terms), len(content_terms)))

    document_count = len(documents)
    average_length = sum(document[3] for document in documents) / document_count or 1.0
    inverse_document_frequency = {
        term: log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
    }
    ranked = []

    for section, content_frequency, title_terms, document_length in documents:
        is_explicit_match = section.number in explicit_references
        score = 0.0
        matched_terms = 0
        title_matches = []
        for term, query_frequency in query_terms.items():
            idf = inverse_document_frequency.get(term)
            if idf is None:
                continue
            content_term_frequency = content_frequency.get(term, 0)
            in_title = term in title_terms
            if content_term_frequency or in_title:
                matched_terms += 1
            if in_title:
                title_matches.append(idf)
                score += idf * 2.0
            if content_term_frequency:
                length_factor = 1.5 * (
                    1 - 0.75 + 0.75 * document_length / average_length
                )
                score += idf * (
                    content_term_frequency * 2.5
                    / (content_term_frequency + length_factor)
                ) * (1 + log(query_frequency))

        if not is_explicit_match:
            if matched_terms == 0:
                continue
            if matched_terms < 2 and not any(idf >= 2.5 for idf in title_matches):
                continue

        if "." not in section.number and not is_explicit_match:
            score *= 0.7
        if not is_explicit_match and score < _MIN_RETRIEVAL_SCORE:
            continue
        ranked.append(
            RetrievedSection(section.number, section.title, section.content, score)
        )

    ranked.sort(
        key=lambda result: (
            result.number not in explicit_references,
            -result.score,
            result.number,
        )
    )
    return ranked[:top_k]


def _markdown_tables(content: str) -> list[tuple[list[str], list[list[str]]]]:
    lines = content.splitlines()
    tables = []
    index = 0
    while index < len(lines):
        if not lines[index].strip().startswith("|"):
            index += 1
            continue

        table_lines = []
        while index < len(lines) and lines[index].strip().startswith("|"):
            table_lines.append(lines[index])
            index += 1
        rows = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in table_lines
        ]
        if len(rows) < 3 or not all(
            re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1]
        ):
            continue
        tables.append((rows[0], rows[2:]))
    return tables


def _scale_currency_amount(value: str, factor: Decimal) -> str | None:
    match = re.fullmatch(
        r"(?P<prefix>[^\d]*)(?P<amount>\d[\d,]*(?:\.\d+)?)", value.strip()
    )
    if not match:
        return None
    amount = Decimal(match.group("amount").replace(",", "")) * factor
    return f"{match.group('prefix')}{format(amount.normalize(), ',f')}"


def _hotel_limit_for_location(
    question: str, content: str, amount: str
) -> str:
    for line in content.splitlines():
        match = re.search(
            r"\bIn\s+(.+?),\s+the hotel limits above are "
            r"(\d+(?:\.\d+)?)%\s+higher\b",
            line,
            re.IGNORECASE,
        )
        if not match:
            continue
        cities = re.split(r",\s*|\s+and\s+", match.group(1))
        if any(
            re.search(rf"\b{re.escape(city.strip())}\b", question, re.IGNORECASE)
            for city in cities
        ):
            adjusted = _scale_currency_amount(
                amount, Decimal(1) + Decimal(match.group(2)) / Decimal(100)
            )
            if adjusted:
                return adjusted
    return amount


def _answer_from_table(question: str, section: RetrievedSection) -> str | None:
    question_lower = question.casefold()
    grade_match = _GRADE_REFERENCE.search(question)
    grade = grade_match.group(1).upper() if grade_match else None

    for headers, rows in _markdown_tables(section.content):
        normalized_headers = [header.casefold() for header in headers]
        header_text = " ".join(normalized_headers)

        if "hotel limit" in header_text and "daily allowance" in header_text:
            question_terms = set(_tokenize(question))
            if "international" in question_terms:
                continue
            hotel_requested = bool(
                re.search(r"\b(hotel|accommodation|lodging)\b", question_lower)
            )
            daily_requested = bool(
                re.search(r"\b(daily allowance|per diem|food)\b", question_lower)
            )
            if not hotel_requested and not daily_requested:
                if "allowance" not in question_lower and "limit" not in question_lower:
                    continue
                return (
                    "The domestic travel policy lists a daily allowance and a "
                    "hotel limit. Which one do you mean?"
                )
            if not grade:
                requested_item = (
                    "hotel limit and daily allowance"
                    if hotel_requested and daily_requested
                    else "hotel limit"
                    if hotel_requested
                    else "daily allowance"
                )
                return (
                    f"The {requested_item} depends on your grade. "
                    "Which grade applies to you?"
                )

            grade_column = next(
                (i for i, header in enumerate(normalized_headers) if header == "grade"),
                None,
            )
            if grade_column is None:
                continue
            matching_row = next(
                (
                    row
                    for row in rows
                    if grade_column < len(row)
                    and row[grade_column].strip().upper() == grade
                ),
                None,
            )
            if matching_row is None:
                continue

            values = {}
            for column_name, requested in (
                ("hotel limit", hotel_requested),
                ("daily allowance", daily_requested),
            ):
                if not requested:
                    continue
                value_column = next(
                    (
                        i
                        for i, header in enumerate(normalized_headers)
                        if column_name in header
                    ),
                    None,
                )
                if value_column is not None and value_column < len(matching_row):
                    values[column_name] = matching_row[value_column]

            if "hotel limit" in values:
                values["hotel limit"] = _hotel_limit_for_location(
                    question, section.content, values["hotel limit"]
                )
            if (
                "daily allowance" in values
                and re.search(r"\bday[\s-]+trips?\b", question_lower)
                and re.search(
                    r"\bday trips? with no overnight stay get half the daily allowance\b",
                    section.content,
                    re.IGNORECASE,
                )
            ):
                half_allowance = _scale_currency_amount(
                    values["daily allowance"], Decimal("0.5")
                )
                if half_allowance:
                    values["daily allowance"] = half_allowance

            if hotel_requested and daily_requested and len(values) == 2:
                return (
                    f"For grade {grade}, the daily allowance is "
                    f"{values['daily allowance']}, and the hotel limit is "
                    f"{values['hotel limit']} per night."
                )
            if "hotel limit" in values:
                return (
                    f"The hotel limit for grade {grade} is "
                    f"{values['hotel limit']} per night."
                )
            if "daily allowance" in values:
                return (
                    f"The daily allowance for grade {grade} is "
                    f"{values['daily allowance']}."
                )

        if "notice period" in header_text and "status" in header_text:
            status_column = normalized_headers.index("status")
            period_column = normalized_headers.index("notice period")
            matching_row = None
            for row in rows:
                if max(status_column, period_column) >= len(row):
                    continue
                status = row[status_column].casefold()
                if grade and _section_supports_grade(status, grade):
                    matching_row = row
                    break
                if not grade and "manager" in question_lower and "manager" in status:
                    matching_row = row
                    break
                if not grade and "probation" in question_lower and "probation" in status:
                    matching_row = row
                    break
                if not grade and "confirmed" in question_lower and "confirmed" in status:
                    matching_row = row
                    break

            if matching_row:
                status = matching_row[status_column].strip()
                period = matching_row[period_column].strip()
                return f"The notice period for {status} is {period}."

            status_options = [
                row[status_column].strip()
                for row in rows
                if max(status_column, period_column) < len(row)
                and row[status_column].strip()
            ]
            if status_options:
                return (
                    "Your notice period depends on your employment status. "
                    "Which status applies to you: "
                    + "; ".join(status_options)
                    + "?"
                )
    return None


def _section_paragraphs(content: str) -> list[list[str]]:
    paragraphs = []
    current_lines = []

    def add_paragraph() -> None:
        if not current_lines:
            return
        text = " ".join(line.strip() for line in current_lines)
        paragraphs.append(
            [
                sentence.strip()
                for sentence in _SENTENCE_BOUNDARY.split(text)
                if sentence.strip()
            ]
        )
        current_lines.clear()

    for line in content.splitlines():
        if not line.strip() or line.lstrip().startswith(("|", "#")):
            add_paragraph()
        elif line.lstrip().startswith(("-", "*")):
            add_paragraph()
            paragraphs.append(
                [
                    sentence.strip()
                    for sentence in _SENTENCE_BOUNDARY.split(line.strip())
                    if sentence.strip()
                ]
            )
        else:
            current_lines.append(line.strip())
    add_paragraph()
    return paragraphs


def _has_supported_context(question: str, section: RetrievedSection) -> bool:
    question_terms = set(_tokenize(question))
    title_terms = set(_tokenize(section.title))
    section_terms = title_terms | set(_tokenize(section.content))

    if question_terms and len(question_terms & section_terms) / len(question_terms) < 0.6:
        return False

    for qualifier in ("probation", "confirmed", "international", "domestic"):
        if qualifier in question_terms and qualifier not in section_terms:
            return False
        if (
            qualifier in ("international", "domestic")
            and qualifier in question_terms
            and qualifier not in title_terms
        ):
            return False

    grade_match = _GRADE_REFERENCE.search(question)
    if grade_match and not _section_supports_grade(section.content, grade_match.group(1)):
        return False

    requested_leave_types = question_terms.intersection(
        {"bereavement", "casual", "earn", "floating", "marriage", "maternity",
         "paternity", "sick", "unpaid"}
    )
    if requested_leave_types and not requested_leave_types.intersection(section_terms):
        return False
    return True


def _section_supports_grade(content: str, requested_grade: str) -> bool:
    if requested_grade.casefold() in content.casefold():
        return True
    if "all grades" in content.casefold():
        return True

    requested_match = re.fullmatch(r"([A-Z])(\d+)", requested_grade, re.IGNORECASE)
    if not requested_match:
        return False
    requested_prefix, requested_number = requested_match.group(1).casefold(), int(
        requested_match.group(2)
    )
    for match in re.finditer(
        r"\b([A-Z])(\d+)\s+to\s+([A-Z])(\d+)\b", content, re.IGNORECASE
    ):
        start_prefix, start_number, end_prefix, end_number = match.groups()
        if (
            start_prefix.casefold() == requested_prefix == end_prefix.casefold()
            and int(start_number) <= requested_number <= int(end_number)
        ):
            return True
    return False


def _is_ambiguous_leave_question(question: str) -> bool:
    terms = set(_tokenize(question))
    leave_categories = {
        "bereavement", "casual", "earn", "floating", "holiday", "lwp",
        "marriage", "maternity", "paternity", "sick", "unpaid",
    }
    return (
        "leave" in terms
        and not terms.intersection(leave_categories)
        and not _is_leave_balance_question(question)
    )


def _is_leave_balance_question(question: str) -> bool:
    return bool(
        set(_tokenize(question)).intersection(
            {"available", "balance", "current", "left", "remaining"}
        )
    )


def _annual_leave_categories(question: str) -> list[str] | None:
    if re.search(r"\b(?:monthly|per month|each month)\b", question, re.I):
        return None
    if not re.search(
        r"\b(annual(?:ly)?|yearly|per year|each year|in a year|a year|entitlements?)\b",
        question,
        re.IGNORECASE,
    ):
        return None
    leave_categories = {
        "bereavement", "casual", "earn", "floating", "marriage", "maternity",
        "paternity", "sick", "unpaid",
    }
    ordered_categories = []
    for term in _tokenize(question):
        if term in leave_categories and term not in ordered_categories:
            ordered_categories.append(term)
    if not ordered_categories:
        return None
    return ordered_categories


def _annual_leave_entitlement_evidence(
    category: str, sections: list[RetrievedSection]
) -> tuple[str, str] | None:
    for section in sections:
        if category not in _tokenize(section.title):
            continue
        for paragraph in _section_paragraphs(section.content):
            for sentence in paragraph:
                sentence_terms = set(_tokenize(sentence))
                if (
                    category in sentence_terms
                    and re.search(r"\b(?:every employee|all employees)\b", sentence, re.I)
                    and re.search(r"\b(?:get|gets|receive|receives)\b", sentence, re.I)
                    and re.search(
                        r"\b(?:in a leave year|per year|each year|annually|yearly)\b",
                        sentence,
                        re.I,
                    )
                ):
                    return section.number, sentence
    return None


def _is_historical_policy_question(question: str) -> bool:
    return bool(
        re.search(
            r"\b(superseded|old|previous|prior|former|outdated|historical)\b",
            question,
            re.IGNORECASE,
        )
        or (
            re.search(r"\b(?:19|20)\d{2}\b", question)
            and re.search(r"\bpolicy\b", question, re.IGNORECASE)
        )
    )


def _current_policy_question(question: str) -> str:
    return re.sub(
        r"\b(?:superseded|old|previous|prior|former|outdated|historical|(?:19|20)\d{2})\b",
        " ",
        question,
        flags=re.IGNORECASE,
    )


def _select_evidence(
    question: str,
    section: RetrievedSection,
    required_evidence_terms: set[str] | None = None,
) -> str | None:
    question_terms = set(_tokenize(question))
    explicit_reference = section.number in _SECTION_REFERENCE.findall(question)
    paragraphs = _section_paragraphs(section.content)
    best: tuple[int, int, int] | None = None
    selected: tuple[int, int, str] | None = None

    for paragraph_index, paragraph in enumerate(paragraphs):
        for sentence_index, sentence in enumerate(paragraph):
            evidence_terms = set(_tokenize(sentence))
            if required_evidence_terms and not required_evidence_terms.issubset(
                evidence_terms
            ):
                continue
            overlap = question_terms.intersection(evidence_terms)
            if not overlap and not explicit_reference:
                continue
            context_terms = evidence_terms | set(_tokenize(section.title))
            if (
                question_terms
                and len(question_terms & context_terms) / len(question_terms) < 0.6
                and not explicit_reference
            ):
                continue
            score = len(overlap)
            if sentence.lstrip().startswith(("-", "*")):
                score += 2
            candidate = (score, -paragraph_index, -sentence_index)
            if best is None or candidate > best:
                best = candidate
                selected = (paragraph_index, sentence_index, sentence)

    if best is None:
        return None

    paragraph_index, sentence_index, sentence = selected
    if question_terms.intersection({"limit", "maximum", "max", "cap"}) and not re.search(
        r"\b(limit|maximum|max|cap|up to|at most)\b", sentence, re.IGNORECASE
    ):
        return None

    paragraph = paragraphs[paragraph_index]
    included_sentences = {sentence_index: sentence}
    for neighbor_index in (sentence_index - 1, sentence_index + 1):
        if 0 <= neighbor_index < len(paragraph):
            neighbor = paragraph[neighbor_index]
            has_exception_context = re.search(
                r"\b(exception|except|unless)\b",
                sentence + " " + neighbor,
                re.IGNORECASE,
            )
            if has_exception_context:
                if question_terms.intersection(_tokenize(neighbor)):
                    included_sentences[neighbor_index] = neighbor

    return re.sub(
        r"\s+",
        " ",
        " ".join(
            re.sub(r"^\s*[-*]\s+", "", included_sentences[index])
            for index in sorted(included_sentences)
        ),
    ).strip()


def _answer_single(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    if not isinstance(question, str) or not question.strip():
        return {"answer": _HR_REFERRAL, "section": None}

    try:
        retrieved = retrieve_sections(question)
    except FileNotFoundError:
        return {"answer": "The handbook is unavailable. Please ask HR.", "section": None}

    if _is_ambiguous_leave_question(question):
        return {
            "answer": (
                "Which type of leave do you mean—casual, earned, sick, or another "
                "leave category?"
            ),
            "section": None,
        }

    if not retrieved:
        return {"answer": _HR_REFERRAL, "section": None}

    historical_question = _is_historical_policy_question(question)
    evidence_question = (
        _current_policy_question(question) if historical_question else question
    )

    if "leave" in set(_tokenize(evidence_question)) and _is_leave_balance_question(
        evidence_question
    ):
        for section in retrieved:
            if "balance" not in set(_tokenize(section.content)):
                continue
            evidence = _select_evidence(evidence_question, section, {"balance"})
            if evidence:
                return {"answer": evidence, "section": section.number}
        return {"answer": _HR_REFERRAL, "section": None}

    entitlement_categories = _annual_leave_categories(evidence_question)
    if entitlement_categories:
        entitlements = [
            _annual_leave_entitlement_evidence(category, retrieved)
            for category in entitlement_categories
        ]
        resolved_entitlements = [
            entitlement for entitlement in entitlements if entitlement is not None
        ]
        if len(resolved_entitlements) != len(entitlements):
            return {"answer": _HR_REFERRAL, "section": None}
        entitlement_answer = " ".join(
            entitlement[1] for entitlement in resolved_entitlements
        )
        if historical_question:
            entitlement_answer = (
                "Under the current policy, "
                + entitlement_answer[0].lower()
                + entitlement_answer[1:]
            )
        return {
            "answer": entitlement_answer,
            "section": resolved_entitlements[0][0],
        }

    retrieved_subsection_chapters = {
        section.number.split(".", 1)[0]
        for section in retrieved
        if "." in section.number
    }
    for section in retrieved:
        if (
            "." not in section.number
            and section.number in retrieved_subsection_chapters
        ):
            continue
        if not _has_supported_context(evidence_question, section):
            continue
        table_answer = _answer_from_table(evidence_question, section)
        if table_answer:
            if historical_question:
                table_answer = "Under the current policy, " + table_answer[0].lower() + table_answer[1:]
            return {"answer": table_answer[:799], "section": section.number}
        evidence = _select_evidence(evidence_question, section)
        if evidence:
            evidence = evidence[0].upper() + evidence[1:] if evidence else evidence
            if len(evidence) <= 799:
                if historical_question:
                    evidence = "Under the current policy, " + evidence[0].lower() + evidence[1:]
                return {"answer": evidence, "section": section.number}

    return {"answer": _HR_REFERRAL, "section": None}


def _split_independent_questions(question: str) -> list[str]:
    parts = re.split(
        r"\s+(?:and|also)\s+(?=(?:is|are|do|does|can|could|will|would|what|how|where|when|who|which)\b)",
        question,
        flags=re.IGNORECASE,
    )
    return [part.strip(" ,;?") for part in parts if part.strip(" ,;?")]


def answer(question: str) -> dict:
    """Answer from handbook evidence, preserving the public response contract."""
    if not isinstance(question, str) or not question.strip():
        return {"answer": _HR_REFERRAL, "section": None}

    parts = _split_independent_questions(question)
    if len(parts) < 2:
        return _answer_single(question)

    results = [_answer_single(part) for part in parts]
    if all(result["section"] is not None for result in results):
        return {
            "answer": " ".join(result["answer"] for result in results),
            "section": results[0]["section"],
        }

    combined = []
    unsupported = False
    for result in results:
        if result["section"] is not None:
            combined.append(result["answer"])
        elif "ask hr" in result["answer"].casefold():
            unsupported = True
        else:
            combined.append(result["answer"])
    if unsupported:
        if not combined:
            return {"answer": _HR_REFERRAL, "section": None}
        combined.append(
            "The handbook does not cover every part of your question. Please ask HR."
        )
    return {
        "answer": " ".join(combined) if combined else _HR_REFERRAL,
        "section": results[0]["section"],
    }
