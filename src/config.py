"""Paths, model settings, and limits for the agent architectures."""

from __future__ import annotations

import os
import hashlib
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "MINIDEV"
SCHEMA_METADATA_PATH = DATA_ROOT / "dev_tables.json"
SCHEMA_CACHE_ROOT = PROJECT_ROOT / "data" / "schema_cache"
RESULTS_ROOT = PROJECT_ROOT / "results"

load_dotenv(PROJECT_ROOT / ".env")

QWEN_CODER_MODEL = "qwen2.5-coder:7b"
LLAMA_MODEL = "llama3.1:8b"
MISTRAL_MODEL = "mistral:7b"
MODEL_IDS = (QWEN_CODER_MODEL, LLAMA_MODEL, MISTRAL_MODEL)
DEFAULT_MODEL_ID = QWEN_CODER_MODEL
MODEL_TEMPERATURE = 0
MODEL_TIMEOUT_MS = 120_000
MODEL_RETRY_POLICY = "none"
MODEL_MAX_OUTPUT_TOKENS = 2_048
MODEL_NUM_CTX = 16_384
OLLAMA_PROVIDER = "ollama"

DB_CONNECT_TIMEOUT_SECONDS = 5
CANDIDATE_TIMEOUT_MS = 30_000
PREVIEW_ROWS = 5
MAX_REVISIONS = 3
EVALUATION_TIMEOUT_MS = 120_000

SCENARIOS = {
    "A": ("single", QWEN_CODER_MODEL, True),
    "B": ("multi", QWEN_CODER_MODEL, True),
    "C": ("single", LLAMA_MODEL, True),
    "D": ("multi", LLAMA_MODEL, True),
    "E": ("single", MISTRAL_MODEL, True),
    "F": ("multi", MISTRAL_MODEL, True),
    "G": ("single", QWEN_CODER_MODEL, False),
    "H": ("multi", QWEN_CODER_MODEL, False),
    "I": ("single", LLAMA_MODEL, False),
    "J": ("multi", LLAMA_MODEL, False),
    "K": ("single", MISTRAL_MODEL, False),
    "L": ("multi", MISTRAL_MODEL, False),
}

ARCHITECTURE_PAIRS = (("A", "B"), ("C", "D"), ("E", "F"),
                      ("G", "H"), ("I", "J"), ("K", "L"))
MODEL_PAIRS = (
    ("A", "C"), ("A", "E"), ("C", "E"),
    ("B", "D"), ("B", "F"), ("D", "F"),
    ("G", "I"), ("G", "K"), ("I", "K"),
    ("H", "J"), ("H", "L"), ("J", "L"),
)
EVIDENCE_PAIRS = (("A", "G"), ("B", "H"), ("C", "I"),
                  ("D", "J"), ("E", "K"), ("F", "L"))

METRIC_FIELDS = (
    "exact_match", "ex", "soft_f1", "r_ves", "valid_sql",
    "latency_seconds", "total_tokens", "model_calls",
)
ROUTING_POLICY = {
    "revision_triggers": ["sql_error", "timeout", "empty_result"],
    "empty_result_includes_all_null_row": True,
    "max_revisions": MAX_REVISIONS,
    "duplicate_revision": "stop_early",
    "connection_error": "stop_without_revision",
    "schema_format": "compact_ddl_with_samples",
}


def experiment_manifest() -> dict[str, object]:
    """Return the configuration that determines a result run's compatibility."""
    from agents.common import prompts as common_prompts
    from agents.single_agent import prompts as single_prompts
    from agents.multi_agent import prompts as multi_prompts

    digest = hashlib.sha256()
    for module in (common_prompts, single_prompts, multi_prompts):
        digest.update(Path(module.__file__).read_bytes())
    endpoint = required_env("OLLAMA_BASE_URL").rstrip("/")
    parsed_endpoint = urlparse(endpoint)
    if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.netloc:
        raise RuntimeError("OLLAMA_BASE_URL must be a valid HTTP or HTTPS URL")
    endpoint_fingerprint = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()
    return {
        "schema_version": 4,
        "provider": OLLAMA_PROVIDER,
        "scenarios": {name: {"architecture": arch, "model_id": model, "evidence": evidence}
                      for name, (arch, model, evidence) in SCENARIOS.items()},
        "max_revisions": MAX_REVISIONS,
        "routing_policy": ROUTING_POLICY,
        "prompt_hash": digest.hexdigest(),
        "model_temperature": MODEL_TEMPERATURE,
        "model_timeout_ms": MODEL_TIMEOUT_MS,
        "model_retry_policy": MODEL_RETRY_POLICY,
        "model_max_output_tokens": MODEL_MAX_OUTPUT_TOKENS,
        "model_num_ctx": MODEL_NUM_CTX,
        "ollama_endpoint_fingerprint": endpoint_fingerprint,
    }


def required_env(name: str) -> str:
    """Read a secret only when its provider is actually used."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not configured in .env or the environment")
    return value
