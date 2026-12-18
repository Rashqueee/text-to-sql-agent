# Text-to-SQL Agent: Single-Agent vs. Multi-Agent Comparison

This repository contains the experimental implementation for comparing single-agent and multi-agent architectures on the Text-to-SQL task using the BIRD Mini-Dev PostgreSQL benchmark (500 questions across 11 databases). For a detailed step-by-step operational runbook, see [RUN_GUIDE.md](RUN_GUIDE.md).

## Experiment Design

The experiment follows a 2×3×2 factorial design across two agent architectures, three Ollama open-weight models, and two external evidence conditions. Each configuration evaluates the same 500 questions, yielding 12 scenarios (`A`–`L`) and 6,000 end-to-end trajectories.

| Evidence Condition | Model | Single-Agent | Multi-Agent |
|---|---|---:|---:|
| With evidence | Qwen2.5-Coder 7B | A | B |
| With evidence | Llama 3.1 8B | C | D |
| With evidence | Mistral 7B | E | F |
| Without evidence | Qwen2.5-Coder 7B | G | H |
| Without evidence | Llama 3.1 8B | I | J |
| Without evidence | Mistral 7B | K | L |

The evaluated Ollama model tags are `qwen2.5-coder:7b`, `llama3.1:8b`, and `mistral:7b`, served via Ollama on a Google Colab NVIDIA L4 GPU and connected to the local runner through an ngrok endpoint configured via environment variables. Decoding uses `temperature = 0`, `num_ctx = 16384`, `num_predict = 2048`, `keep_alive = 30m`, a 120-second request timeout, a 1-token warm-up call on each model switch, and no automatic client retries.

Eight metrics are reported in their native units: *Exact Match* (PostgreSQL AST via `pglast`), *Execution Accuracy*, *Soft F1-Score*, R-VES, *Valid SQL Rate*, *Latency*, *Token Consumption*, and *LLM Calls*. Architecture comparisons hold model and evidence constant, model comparisons hold architecture and evidence constant, and evidence comparisons hold model and architecture constant (on the 498 questions with non-empty official evidence).

## Pipeline Components

The **single-agent** pipeline uses one SQL Agent to generate the initial SQL query and perform conditional multi-turn revisions. The **multi-agent** pipeline separates the workflow into three roles: a **Selector** that identifies relevant tables/columns and prunes the compact DDL schema catalog (which includes up to three read-only sample values per column), a **Decomposer** that generates sub-questions, sub-SQLs, and an explicit `final_sql` over the pruned schema, and a **Refiner** that always receives the full schema catalog during conditional revisions. Intermediate sub-SQLs from the Decomposer are not executed.

Every candidate SQL query is executed via `execute_tool` inside a read-only PostgreSQL transaction with a 30-second statement timeout and a 5-row result preview limit. Execution outcomes of `sql_error`, `timeout`, or `empty_result` (0 rows or a single all-`NULL` aggregate row) trigger up to three revisions after the initial candidate, with early stopping (`duplicate_revision`) if the model repeats a normalized candidate query. Ground-truth SQL is strictly isolated in the separate evaluator (120-second timeout) and never enters prompts, agent state, or tools.

## Repository Structure

- `src/`: LangGraph definitions, single-agent and multi-agent nodes/prompts/states, PostgreSQL connector, configuration, and schema catalog utilities.
- `scripts/`: PostgreSQL setup (`01_setup_postgres.ps1`), data/schema preparation (`02_prepare_data.py`), experiment runner (`03_run.py`), evaluator (`04_evaluate.py`), paired analysis (`05_analyze.py`), and plotting (`06_plot_results.py`).
- `tests/`: Unit tests (`test_experiment.py`) and a single-question manual smoke test (`test_ollama.py`).
- `notebooks/`: Google Colab notebook for running Ollama and ngrok (`ollama.ipynb`).
- `data/raw/`: Official BIRD Mini-Dev files and PostgreSQL dump (prepared locally, git-ignored).
- `data/schema_cache/`: Cached schema catalogs built from metadata and PostgreSQL (generated locally, git-ignored).
- `results/`: Prepared artifacts, per-question records, evaluations, analysis summaries, and figures (generated locally, git-ignored).

## Prerequisites

- Python 3.10+ and `uv`
- PostgreSQL and `psql`
- Official BIRD Mini-Dev PostgreSQL dataset
- A running Ollama instance reachable via `OLLAMA_BASE_URL`

Ensure the three Ollama model tags listed above are pulled and the Ollama/ngrok runtime is active before starting the runner. The official PostgreSQL dump specifies `xiaolongli` as table owner; create that role before loading the dump. The setup script uses `psql` with default user `postgres` and database `BIRD`, while the application connects via `BIRD_DATABASE_URL` using a read-only PostgreSQL account. Never commit credentials or private endpoints to the repository.

## Setup and Usage

1. Install Python dependencies from the repository root:

   ```powershell
   uv sync
   ```

2. Place the official BIRD Mini-Dev files under `data/raw/MINIDEV/` and the PostgreSQL dump under `data/raw/MINIDEV_postgresql/`. Prepare the `BIRD` database and `xiaolongli` role before importing.

3. Copy `.env.example` to `.env` and set `BIRD_DATABASE_URL` (read-only PostgreSQL connection) and `OLLAMA_BASE_URL` (active Ollama endpoint). Do not commit `.env`.

4. Load the database dump, build schema caches, run the experiment, evaluate final SQL queries, compute paired analyses, and generate result plots:

   ```powershell
   .\scripts\01_setup_postgres.ps1 -User postgres -Database BIRD
   uv run python scripts/02_prepare_data.py
   uv run python scripts/03_run.py --new-run
   uv run python scripts/04_evaluate.py
   uv run python scripts/05_analyze.py
   uv run python scripts/06_plot_results.py
   ```

   Experiments can also be executed partially by scenario or per-session limit (within the same `run_id`) and monitored locally:

   ```powershell
   uv run python scripts/03_run.py --new-run --scenarios A B
   uv run python scripts/03_run.py --scenarios G H
   uv run python scripts/03_run.py --scenarios F --limit 250
   uv run python scripts/03_run.py --status
   uv run python scripts/04_evaluate.py --scenarios A B
   ```

The runner automatically resumes any existing run whose `manifest.json` matches the active configuration, and `scripts/04_evaluate.py` evaluates completed records incrementally. Use `--new-run` only when starting a fresh run from scratch or after changing the experiment configuration.

To run a quick single-question smoke test once the schema cache is ready:

```powershell
uv run python tests/test_ollama.py --question-id 236 --model qwen2.5-coder:7b --architecture single
```

Pass `--without-evidence` to test without external evidence.

## Output Artifacts

The runner writes per-question trajectories and `manifest.json` under `results/<run_id>/records/`. The evaluator saves *Exact Match*, *Execution Accuracy*, *Soft F1-Score*, R-VES, and *Valid SQL Rate* under `results/<run_id>/evaluations/`. The analysis script outputs `summary.json`, `summary.md`, `scenarios.csv`, `pairs.csv`, and `groups.csv` under `results/<run_id>/analysis/`, and `scripts/06_plot_results.py` generates five PNG charts under `results/<run_id>/analysis/figures/`.

Latency measures end-to-end graph execution after the schema catalog is loaded, including remote LLM inference and candidate SQL execution. Catalog loading, model/graph initialization, gold SQL evaluation, and R-VES timing are excluded from graph latency. Missing token metadata is recorded explicitly as `null`.

## Additional Guides

- [Full Experiment Run Guide](RUN_GUIDE.md)
- [Ollama Server Notebook (Google Colab)](notebooks/ollama.ipynb)
