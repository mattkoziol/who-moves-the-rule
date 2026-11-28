# Who Moves the Rule?

Do the paragraphs of a proposed EPA rule that draw more public comment get rewritten more often before the rule is
final, and does it matter who commented? Two major EPA rules whose comment periods ran in 2023 and were finalized in 2024:

| Rule | Docket | Proposed → final (Federal Register) |
|---|---|---|
| PFAS National Primary Drinking Water Regulation | EPA-HQ-OW-2022-0114 | 2023-05471 → 2024-07773 |
| Multi-Pollutant Emissions Standards, Model Years 2027+ | EPA-HQ-OAR-2022-0829 | 2023-07974 → 2024-06214 |

## Dashboard

`python -m streamlit run streamlit_app.py` (reads only `data/app/`, committed).

## Pipeline

| Step | Output |
|---|---|
| `python3 fetch.py EPA-HQ-OW-2022-0114 EPA-HQ-OAR-2022-0829` | comment JSON + attachment text from the public Mirrulations S3 mirror into `data/raw/` |
| `python3 01_rules.py` | `data/paragraphs.parquet`: each proposed rule paragraph, its closest final paragraph, similarity, revised flag |
| `python3 02_comments.py` | `data/comments.parquet`: submitter, form-letter campaigns, merged multi-part filings, commenter type (llama3.1:8b via Ollama, cached in `data/llm_cache.jsonl`) |
| `python3 03_match.py` | `data/matches.parquet`, `data/citations.parquet`, `data/match_eval.json`: comment chunks matched to paragraphs (TF-IDF + nomic-embed-text), evaluated against section citations |
| `python3 04_analyze.py` | `data/results.json`: revision rates with bootstrap CIs, risk ratios (Mantel-Haenszel across rules), logistic odds ratios |
| `python3 05_export.py` | `data/app/`: slim tables for the dashboard |

Steps 2–3 need Ollama running locally with `llama3.1:8b` and `nomic-embed-text`. Tests: `python3 -m pytest`.

Design and plan: `docs/`.
