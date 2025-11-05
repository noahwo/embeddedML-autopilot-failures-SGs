# Repository Guidelines

## Project Structure & Module Organization
The repository is organized around Python tooling that analyses Embedded ML Autopilot logs. Core utilities live in `scripts/`, with each module tackling a single step (log parsing, error tagging, distribution checks). Raw `.log` captures reside in `data/raw_logs/`, intermediate JSON exports in `data/json/`, and curated summaries in `data/parsed_errors/`. Place new experimental notebooks or ad-hoc assets under a dedicated subfolder to keep the main data flow uncluttered.

## Build, Test, and Development Commands
- `python scripts/jsonize_logs.py data/raw_logs/` — converts raw experiments into structured JSON files under `data/json/`.
- `python scripts/classify_errors.py data/json/ -f` — classifies every parsed JSON file and refreshes the frequency CSVs in `data/parsed_errors/`.
- `python scripts/classify_errors_fixed.py data/json/parsed_errors_codestral_psg_default.json` — quick spot-check with the lean classifier; swap in whichever sample you are curating.
Use Python 3.10+ and a lightweight virtual environment (`python -m venv .venv && source .venv/bin/activate`) before installing any optional dependencies.

## Coding Style & Naming Conventions
Follow PEP 8 defaults: four-space indentation, `snake_case` functions, and `CamelCase` dataclasses (see `scripts/classify_errors_fixed.py`). Keep modules import-light and functional, returning plain dicts or dataclasses that callers can serialize. Document CLI entry points with argparse help text or a short module docstring, and prefer explicit type hints for public APIs.

## Testing Guidelines
No automated suite ships with the repository, so contributors should add focused checks alongside new heuristics. A good pattern is to drop reproducible JSON fixtures under `data/json/fixtures/` (git-tracked) and invoke classifiers directly in a `pytest` module or lightweight script. Always regenerate `data/parsed_errors/overall_frequency_report.csv` after changes and verify that category counts remain sensible.

## Commit & Pull Request Guidelines
Existing history favors short, imperative subject lines (e.g., “Update README.md”). Mirror that style, keep subjects under ~70 characters, and expand on rationale in the body when behavior changes. Pull requests should summarize the data or scripts touched, list regenerated artifacts, and link to tracking issues or datasets. Include before/after snippets or command outputs when classifier behavior shifts.

## Data Handling & Reproducibility
Large raw logs belong in `data/raw_logs/` but avoid committing private or proprietary payloads. Whenever you ship derived CSVs or JSON, mention the source log set and classifier version in the PR. If a script alters on-disk structure, update `README.md` or this guide so downstream analyses stay reproducible.
