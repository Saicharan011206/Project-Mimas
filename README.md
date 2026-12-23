# Project Mimas

Agentic commerce simulator CLI (V1).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

## Layout

- `src/mimas/cli.py` — Typer + Rich CLI entrypoint
- `src/mimas/config.py` — Environment settings
- `src/mimas/schemas.py` — Pydantic v2 contracts
- `src/mimas/db/` — SQLModel tables and repository
- `src/mimas/engine/` — Prompt builder and async LLM evaluator
- `profiles/smartphones/` — User-Memory AI profile JSON files
- `tests/` — Test suite
