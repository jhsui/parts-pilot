"""Settings read from environment variables (and a local .env file, if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    model: str
    effort: str
    db_path: Path
    docs_dir: Path
    raw_dir: Path
    max_tool_rounds: int = 6


def get_settings() -> Settings:
    return Settings(
        model=os.getenv("PARTSPILOT_MODEL", "claude-opus-5-5"),
        effort=os.getenv("PARTSPILOT_EFFORT", "medium"),
        db_path=Path(os.getenv("PARTSPILOT_DB_PATH", str(ROOT / "data" / "partspilot.db"))),
        docs_dir=ROOT / "data" / "docs",
        raw_dir=ROOT / "data" / "raw",
    )


def has_api_credentials() -> bool:
    """True if the Anthropic SDK will find credentials in the environment."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
