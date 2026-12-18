"""Prompt composition for the single SQL Agent."""

from agents.common.prompts import BOUNDARY, DECOMPOSITION, GENERATION, LINKING, REVISION


SINGLE_AGENT_PROMPT = "\n".join((
    "You are the SQL Agent.",
    BOUNDARY,
    LINKING,
    DECOMPOSITION,
    GENERATION,
    REVISION,
    "Return only one PostgreSQL SELECT query as plain text.",
))
INITIAL_PROMPT = SINGLE_AGENT_PROMPT
REVISION_PROMPT = SINGLE_AGENT_PROMPT
