# AZ4C Level 4: HR Policy Assistant

## Project Overview

This project answers employee questions using the generated Markdown employee handbook as its source of truth. It retrieves relevant numbered sections, extracts handbook-supported evidence, and returns a concise answer with its section reference. When the handbook does not support an answer, the assistant refers the employee to HR instead of guessing.

## Key Features

- Loads the handbook from `data/handbook.md` by default; `HANDBOOK_PATH` can point to another handbook.
- Parses numbered Markdown sections and excludes superseded Appendix A content.
- Retrieves relevant sections with deterministic, standard-library BM25-style lexical ranking.
- Weights section titles and normalizes query terms using stop-word filtering, simple stemming, and terminology aliases.
- Extracts answers from relevant prose or table rows, with checks for context, grade and policy conditions.
- Clarifies ambiguous questions and refers unsupported or incomplete requests to HR.
- Returns the public response shape `{"answer": str, "section": str | None}`.

## Architecture and Workflow

```text
Employee Question
    -> Query Processing
    -> Handbook Section Retrieval
    -> Evidence Validation
    -> Deterministic Answer Generation
    -> Answer and Section Reference
```

1. **Query processing:** Tokenizes the question, filters common words, normalizes terms, and applies a small set of terminology aliases.
2. **Section retrieval:** Parses the current handbook and ranks matching sections using BM25-style lexical scores, with additional weight for title matches. Explicit section references receive priority.
3. **Evidence validation:** Checks that the retrieved section supports the question's context and relevant qualifiers. It selects matching sentences or table entries; unsupported details are not filled in from general knowledge.
4. **Answer generation:** Produces an answer from the selected evidence, or asks a focused clarification or refers the employee to HR. The returned section identifies the supporting handbook section.

## Project Structure

```text
AZ4C_HrPolicy/
├── assistant/
│   ├── __init__.py       # Exports answer
│   ├── qa.py             # Loading, parsing, retrieval, and deterministic answers
│   └── llm.py            # Optional OpenAI-compatible chat client; not used by answer()
├── data/
│   ├── generate.py       # Generates personalized handbook and sample questions
│   ├── handbook.md       # Generated policy source
│   └── sample_qa.json    # Generated sample questions and expected facts
├── tests/
│   └── test_sample.py    # Sample and regression tests
├── README.md
├── RESEARCH.md
└── requirements.txt
```

## Technology Stack

- Python 3.10 or newer
- Python standard library for handbook parsing, lexical retrieval, answer extraction, and the optional HTTP chat client
- pytest for automated tests

The default `answer()` pipeline does not use a language model, embeddings, or a vector database. `assistant/llm.py` provides a separate optional chat helper; `answer()` does not call it.

## Prerequisites

- Windows with PowerShell
- Python 3.10 or newer available on `PATH`, including the `py` launcher
- The invitation email used to generate your personalized assignment data

No model server or API key is required to run the default assistant.

## Installation and Setup

Run these commands from the repository root in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements file contains pytest. If PowerShell prevents script activation due to its execution policy, use the virtual environment's interpreter directly, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Handbook Data Generation

The generator requires the email address from your assignment invitation:

```powershell
python data\generate.py --me your.invitation@email.example
```

Replace the example address with your invitation email. The command writes personalized `data\handbook.md` and `data\sample_qa.json`, replacing files at those paths. If your assignment data has already been generated, do not rerun it unless you intend to regenerate those files. Do not edit the generated policy values manually.

## Running the Assistant

From the repository root, import the public function and pass it a question:

```powershell
python -c "from assistant import answer; print(answer('How many casual leaves do I get in a year?'))"
```

There is no separate command-line assistant entry point. The supported interface is `answer(question)`, also available as `from assistant import answer`.

## Example Questions and Responses

These outputs are verified against the generated handbook currently in this repository. Personalized values and section numbers can differ when the handbook is regenerated.

```python
from assistant import answer

answer("How many casual leaves do I get in a year?")
# {'answer': 'Every employee gets 8 days of casual leave (CL) in a leave year.',
#  'section': '4.1'}

answer("Is there a free bus from the railway station to the office?")
# {'answer': 'The handbook does not cover this. Please ask HR.',
#  'section': None}
```

The function returns a Python dictionary with exactly two keys: `answer` and `section`. The section is a string when the answer is supported, and `None` when the handbook does not provide the requested information.

## Running Tests

From the repository root:

```powershell
python -m pytest -q
```

The suite includes the generated sample questions and regression tests for parsing, retrieval, dynamic handbook values, table answers, clarification, safe referrals, and invalid input.

## Design Decisions

- **Use the handbook dynamically:** Policy values and section IDs are read from the generated data instead of being encoded as answer mappings.
- **Prefer lexical retrieval:** Handbook questions often include exact terms, grades, values, and section references. A lightweight BM25-style approach avoids extra runtime services and dependencies.
- **Keep answers deterministic:** Evidence extraction and table handling are implemented with Python rules, making answers traceable to handbook text.
- **Fail safely:** If retrieved evidence does not support the requested fact, the assistant asks for clarification or directs the employee to HR.
- **Keep optional model code separate:** The generic chat helper in `assistant/llm.py` is not connected to the default answer path.

## Limitations

- Lexical retrieval and text-matching rules may miss unusual paraphrases or handbook formats.
- This is not a conversational assistant: it does not retain prior answers or employee-specific information such as a current leave balance.
- The default pipeline does not use an LLM; a request that cannot be resolved from handbook evidence may be referred to HR.
- The generated sample questions are a small regression set, not a guarantee of accuracy for every possible handbook or question.

## AI Usage Disclosure

AI coding assistance was used during development to help implement, review, test, and document the project. This is development-time assistance only: the default assistant does not send employee questions to an AI model or use an LLM to generate answers. The project maintainer is responsible for understanding and validating the submitted code.
