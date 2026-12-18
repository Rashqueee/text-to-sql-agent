# Full Experiment Run Guide (6,000 Trajectories, NVIDIA L4 GPU)

This guide provides step-by-step operational instructions for running the full 12-scenario × 500-question BIRD Mini-Dev PostgreSQL experiment (6,000 trajectories) using `uv` and an Ollama server hosted on Google Colab (**NVIDIA L4 GPU**).

Estimated total runtime on an **NVIDIA L4** GPU:
- **Qwen2.5-Coder 7B (`A, B, G, H` — 2,000 trajectories):** ~3.5–5 hours
- **Llama 3.1 8B (`C, D, I, J` — 2,000 trajectories):** ~4.5–6.5 hours
- **Mistral 7B (`E, F, K, L` — 2,000 trajectories):** ~8–12 hours
- **Total LLM inference (`scripts/03_run.py`):** ~16–23 hours
- **Local PostgreSQL evaluation (`scripts/04_evaluate.py`):** ~25–40 minutes (no Colab required)
- **Paired analysis (`scripts/05_analyze.py`) and plotting (`scripts/06_plot_results.py`):** < 1 minute

## 1. Preparing the Ollama Server on Google Colab (NVIDIA L4)

1. Open `notebooks/ollama.ipynb` in Google Colab and select **`Runtime → Change runtime type → L4 GPU`**.
2. Ensure all **9 Colab Secrets** are configured with *Notebook access* enabled:
   - `OLLAMA_HOST` = `0.0.0.0:11434`
   - `OLLAMA_CONTEXT_LENGTH` = `16384`
   - `OLLAMA_FLASH_ATTENTION` = `1`
   - `OLLAMA_KV_CACHE_TYPE` = `q8_0`
   - `OLLAMA_NUM_PARALLEL` = `1`
   - `OLLAMA_MAX_LOADED_MODELS` = `1`
   - `OLLAMA_KEEP_ALIVE` = `30m`
   - `NGROK_AUTHTOKEN` (your ngrok authentication token)
   - `NGROK_DOMAIN` (your static ngrok domain used throughout the experiment)
3. Execute **Cells 1 through 6** in order:
   - **Cell 1 (`!nvidia-smi`):** Verify that an **NVIDIA L4 (24 GB VRAM)** GPU is attached.
   - **Cells 2–3 (Ollama install & server):** Wait until the readiness message prints `Server Ollama v... siap (ctx=16384, kv=q8_0, fa=1, keep_alive=30m).`
   - **Cell 4 (Model pull & `!ollama list`):** Pull `llama3.1:8b`, `mistral:7b`, and `qwen2.5-coder:7b`. Save the `!ollama list` output to record exact model digests and quantization tags.
   - **Cell 5 (ngrok tunnel):** Start your static ngrok tunnel.
   - **Cell 6 (VRAM & `/api/ps` monitor):** Keep this cell running to prevent idle disconnects and monitor VRAM usage.

## 2. Local Pre-Flight Checks (`uv`)

Ensure the local PostgreSQL service is running, system sleep is disabled while the runner is active, and `.env` is configured (`BIRD_DATABASE_URL` using a read-only PostgreSQL user and `OLLAMA_BASE_URL` pointing to your static ngrok domain).

Run from the repository root:

```powershell
uv run python scripts/03_run.py --status
uv run python tests/test_ollama.py --question-id 236 --model qwen2.5-coder:7b --architecture single
```

Readiness checklist:
- `--status` prints `No active run found (results/latest_run.json does not exist).`
- `test_ollama.py` returns `"execution_status": "success"` and `"stop_reason": "execution_passed"`.
- Cell 6 in Colab confirms `ctx=16384`.
- *(Note: run `uv sync` if local dependencies are not yet synced, and run `uv run python scripts/02_prepare_data.py` if `data/schema_cache/*.json` has not been generated yet.)*

## 3. Running 6,000 Trajectories (Option A or Option B)

Both options write to the exact same `run_id` and `manifest.json` format and are 100% interchangeable. You may switch between Option A and Option B at any time as long as you **do not pass `--new-run` again after the run starts**.

### Option A — Single-Command Full Run (`A` → `L`)

Runs all 12 scenarios sequentially in one command:

1. **Start the full experiment from scratch:**

   ```powershell
   uv run python scripts/03_run.py --new-run
   ```

2. **Monitor progress anytime from a separate PowerShell window (without interrupting the runner or Colab):**

   ```powershell
   uv run python scripts/03_run.py --status
   ```

3. **If interrupted (Colab timeout or network drop), restart Colab L4 (Cells 1–6) and resume WITHOUT `--new-run`:**

   ```powershell
   uv run python scripts/03_run.py
   ```

### Option B — Staged Partial Runs by Model Block (Recommended for Session Control)

Grouping scenarios by model keeps model switches to just three, runs architecture and evidence pairs close together in time, and allows local evaluation after each block. **Pass `--new-run` only on the very first command in Block 1.**

**Block 1 — Qwen2.5-Coder 7B (2,000 trajectories, ~3.5–5 hours on L4):**

```powershell
uv run python scripts/03_run.py --new-run --scenarios A B
uv run python scripts/03_run.py --scenarios G H
uv run python scripts/04_evaluate.py
uv run python scripts/03_run.py --status
```

**Block 2 — Llama 3.1 8B (2,000 trajectories, ~4.5–6.5 hours on L4):**

```powershell
uv run python scripts/03_run.py --scenarios C D
uv run python scripts/03_run.py --scenarios I J
uv run python scripts/04_evaluate.py
uv run python scripts/03_run.py --status
```

**Block 3 — Mistral 7B (2,000 trajectories, ~8–12 hours on L4):**

```powershell
uv run python scripts/03_run.py --scenarios E
uv run python scripts/03_run.py --scenarios F
uv run python scripts/03_run.py --scenarios K
uv run python scripts/03_run.py --scenarios L
uv run python scripts/04_evaluate.py
uv run python scripts/03_run.py --status
```

- **Splitting long scenarios (optional):** For `F` or `L`, you can split execution into two 250-question sessions using `--limit 250`:

  ```powershell
  uv run python scripts/03_run.py --scenarios F --limit 250
  ```

  Run the same command again in the next session to finish the remaining 250 questions.
- **Resuming after an interruption:** Restart Colab L4 (Cells 1–6) and re-run the last `--scenarios ...` command **without `--new-run`**.

## 4. Final Evaluation, Analysis, and Visualization

Once all **6,000 trajectories** are complete (Colab can be shut down, as this phase runs entirely on local PostgreSQL):

1. **Run remaining evaluations to 100% completion:**

   ```powershell
   uv run python scripts/04_evaluate.py
   ```

2. **Verify 6,000/6,000 completeness before analysis:**

   ```powershell
   uv run python scripts/03_run.py --status
   ```

   Confirm that the output shows **`Records: 6000/6000 (100.0%)`** and **`Evaluations: 6000/6000 (100.0%)`**.

3. **Run paired analysis (< 1 minute):**

   ```powershell
   uv run python scripts/05_analyze.py
   ```

4. **Generate the five result figures:**

   ```powershell
   uv run python scripts/06_plot_results.py
   ```

Final outputs are written to `results/<run_id>/analysis/`:
- `summary.json` and `summary.md` (summaries for all 12 scenarios and 24 paired architecture, model, and evidence comparisons)
- `scenarios.csv`, `pairs.csv`, and `groups.csv`
- `figures/bab6_*.png` (five 300-DPI Matplotlib PNG charts)

## 5. Safe Pause, Laptop Shutdown / Relocation, and Recovery

Each question result is written atomically (`*.tmp` → `replace()` to `<question_id>.json`) immediately upon completion, and `Ctrl+C` (`KeyboardInterrupt`) is not written as a `model_error` record.

### Before Shutting Down or Moving Your Laptop

1. **Stop the runner cleanly with `Ctrl+C`:** Press `Ctrl+C` in the terminal running `scripts/03_run.py` (ideally right after a progress line is printed) and wait for the PowerShell prompt to return.
2. **Check local progress:** Run `uv run python scripts/03_run.py --status` to confirm records are saved cleanly and inspect `Stop Reasons`.
3. **Stop the Colab runtime (for long breaks):** In Google Colab, click **`Runtime → Disconnect and delete runtime`** so L4 GPU compute units are not consumed while offline.
4. **Shut down the laptop normally.**

> **What to avoid:** Do not close the laptop lid (sleep) or disconnect Wi-Fi while `03_run.py` is actively running, as 1–2 in-flight requests may be recorded as `stop_reason: "model_error"` before the fail-fast guard (3 consecutive infrastructure errors) halts the run.

> **Scheduled stop tip:** If you only have a fixed window before leaving (e.g., 1–2 hours), pass `--limit 100` (or `--scenarios <X> --limit 100`) so the script stops cleanly on its own without manual interruption.

### After Restarting at the New Location

1. Confirm the local PostgreSQL service is running.
2. Reopen `notebooks/ollama.ipynb` in Google Colab on an **NVIDIA L4** runtime and run **Cells 1–6** until Ollama (`ctx=16384`) and the static ngrok tunnel are live.
3. Check local status and resume **WITHOUT `--new-run`**:

   ```powershell
   uv run python scripts/03_run.py --status
   uv run python scripts/03_run.py
   ```

   *(Or re-run your last `--scenarios ...` command if using Option B.)* The runner validates `manifest.json`, performs a 1-token warm-up for the active model, skips all completed `<question_id>.json` files, and continues from the next pending question.

## 6. Mandatory Rules During Execution

- **Do not pass `--new-run` again** once the experiment has started, ensuring all 6,000 trajectories remain inside one `run_id`.
- **Do not mix GPU types:** All 12 scenarios (`A`–`L`) must run on an **NVIDIA L4** so latency comparisons across architectures and models remain fair.
- **Do not modify configuration mid-run:** Avoid changing `NGROK_DOMAIN`, `src/config.py`, `src/agents/*/prompts.py`, or `data/schema_cache/*.json` before `05_analyze.py` completes, as `manifest.json` validation will reject mismatched resumes.
- **Back up results immediately upon completion:** Archive `results/<run_id>/` as soon as evaluation, analysis, and plotting are finished.
