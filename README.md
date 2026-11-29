# Who Moves the Rule?

Do the paragraphs of a proposed EPA rule that draw more public comment get rewritten more often before the rule is
final, and does it matter who commented? Five EPA rules, from four EPA offices, proposed in 2023 and finalized in
2024 (defined in `config.py`):

| Rule | Docket | Proposed → final (Federal Register) |
|---|---|---|
| PFAS National Primary Drinking Water Regulation | EPA-HQ-OW-2022-0114 | 2023-05471 → 2024-07773 |
| Multi-Pollutant Emissions Standards, Model Years 2027+ light/medium duty | EPA-HQ-OAR-2022-0829 | 2023-07974 → 2024-06214 |
| Greenhouse Gas Emissions Standards for Heavy-Duty Vehicles, Phase 3 | EPA-HQ-OAR-2022-0985 | 2023-07955 → 2024-06809 |
| Legacy Coal Combustion Residuals Surface Impoundments | EPA-HQ-OLEM-2020-0107 | 2023-10048 → 2024-09157 |
| Methylene Chloride; Regulation Under TSCA | EPA-HQ-OPPT-2020-0465 | 2023-09184 → 2024-09606 |

A comment counts when it was received between 30 days before the proposal's publication and the final rule's
publication (older dockets also hold comments on other actions).

## Dashboard

Live: **https://who-moves-the-rule.streamlit.app**

`pip install -r requirements.txt` then `python -m streamlit run streamlit_app.py`. The app reads only `data/app/`,
which is committed, so it runs without rebuilding anything.

## Reproduce the pipeline

Setup (macOS; Python 3.12+):

```bash
pip install -r requirements-pipeline.txt
swiftc tools/ocr.swift -o tools/ocr          # OCR for scanned PDFs (macOS Vision)
ollama pull llama3.1:8b && ollama pull nomic-embed-text   # Ollama must be running for steps 02-03
```

Raw data (several GB of comment JSON and attachments, which are streamed to text) is not committed; `fetch.py` downloads it
from the public [Mirrulations](https://mirrulations.s3.amazonaws.com) mirror of Regulations.gov, and `01_rules.py`
reads rule text from the Federal Register API. No API key is needed.

| Command | Produces |
|---|---|
| `python3 fetch.py` (or rule keys, e.g. `trucks coal_ash`) | `data/raw/`: comment JSON and attachment text for comments inside each rule's window, OCR for scans |
| `python3 01_rules.py` | `data/paragraphs.parquet`: each proposed paragraph or table, its closest final text, similarity, rewritten flag |
| `python3 02_comments.py` | `data/comments.parquet`: submitter, form-letter groups, merged multi-part filings, commenter type (llama3.1:8b, cached in `data/llm_cache.jsonl`; reviewed corrections in `data/type_overrides.csv`) |
| `python3 03_match.py` | `data/matches.parquet`, `data/citations.parquet`, `data/match_eval.json`: matcher accuracy table (random, TF-IDF, embedding, combined, with spreads) and the comment-to-paragraph links |
| `python3 04_analyze.py` | `data/results.json` and `data/para_results.parquet`: rewrite rates, rule-adjusted risk ratios by measure and commenter type, regressions, threshold sensitivity (all printed to the console) |
| `python3 05_export.py` | `data/app/`: the tables every dashboard chart is drawn from |
| `python3 06_figures.py` | `figures/`: every slide and report figure and table, as 300-dpi PNG and vector PDF (drawn from `data/app/`, so it runs without the raw data) |

Each step is deterministic (fixed seeds; LLM calls at temperature 0 and cached). Tests: `python3 -m pytest`.

Design notes: `docs/`.
