from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


class ConfigurationError(RuntimeError):
    """Raised when required application configuration is missing."""


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    project_root: Path
    raw_data_directory: Path
    processed_data_directory: Path
    sec_user_agent: str

    @classmethod
    def from_environment(cls) -> Settings:
        sec_user_agent = os.getenv("SEC_USER_AGENT", "").strip()

        if not sec_user_agent:
            raise ConfigurationError(
                "SEC_USER_AGENT is missing. Add your name and contact email "
                "to the local .env file."
            )

        return cls(
            project_root=PROJECT_ROOT,
            raw_data_directory=PROJECT_ROOT / "data" / "raw",
            processed_data_directory=PROJECT_ROOT / "data" / "processed",
            sec_user_agent=sec_user_agent,
        )