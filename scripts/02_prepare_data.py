"""Build the complete schema cache after importing PostgreSQL."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from schema import prepare_schema_cache


if __name__ == "__main__":
    print(f"Cached {prepare_schema_cache()} database catalogs in data/schema_cache")
