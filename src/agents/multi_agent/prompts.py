"""Role-specific prompt composition from shared task instructions."""

from agents.common.prompts import BOUNDARY, DECOMPOSITION, GENERATION, LINKING, REVISION


SELECTOR_PROMPT = "\n".join((
    "You are the Selector.", BOUNDARY, LINKING,
    "Include EVERY table needed for filtering, output, and joins (including bridge and lookup tables),",
    "and include all primary-key and foreign-key join columns for those tables.",
    'Return only one JSON object: {"schema_focus": {"tables": ["table"], "columns": {"table": ["column"]}}, "schema_rationale": "short reason"}.',
    "A table may have an empty column list for COUNT(*). Do not write SQL.",
))
DECOMPOSER_PROMPT = "\n".join((
    "You are the Decomposer.", BOUNDARY, LINKING, DECOMPOSITION, GENERATION,
    "For a simple question, use one sub-question and one matching sub-SQL. For a complex question,",
    "progress through two to five aligned sub-questions and complete sub-SQLs in ONE single JSON object.",
    "Never output multiple separate JSON objects. Put the complete PostgreSQL query that answers the",
    'entire original question in "final_sql".',
    'Return only ONE JSON object: {"sub_questions": ["step 1", "full question"], "sub_sqls": ["SELECT ...", "SELECT ..."], "final_sql": "SELECT ..."}.',
    'Example format: {"sub_questions": ["Count items per category"], "sub_sqls": ["SELECT category FROM items GROUP BY category ORDER BY COUNT(*) DESC LIMIT 1"], "final_sql": "SELECT category FROM items GROUP BY category ORDER BY COUNT(*) DESC LIMIT 1"}',
))
REFINER_PROMPT = "\n".join((
    "You are the Refiner.", BOUNDARY, LINKING, GENERATION, REVISION,
    "You receive the COMPLETE schema catalog. If Selector's schema_focus or Decomposer's sub_sqls",
    "missed a table, join key, or column, use the complete catalog to fix it.",
    "Return only one revised PostgreSQL SELECT query as plain text.",
))
