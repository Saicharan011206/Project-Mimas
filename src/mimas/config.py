"""Environment settings (LLM base_url, api_key, model, database_url)."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel


def _default_profiles_dir() -> Path:
    """Resolve the profiles directory from CWD or repository root."""
    cwd_profiles = Path("profiles")
    if cwd_profiles.exists():
        return cwd_profiles
    return Path(__file__).resolve().parents[2] / "profiles"


class Settings(BaseModel):
    """Runtime configuration loaded from environment variables."""

    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.15
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/mimas"
    profiles_dir: Path = _default_profiles_dir()


def load_settings() -> Settings:
    """Load environment variables from .env and return validated settings."""
    load_dotenv()
    profiles_env = os.getenv("MIMAS_PROFILES_DIR")
    return Settings(
        llm_base_url=os.getenv(
            "LLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.0-flash"),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.15")),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://postgres:postgres@localhost:5432/mimas",
        ),
        profiles_dir=Path(profiles_env) if profiles_env else _default_profiles_dir(),
    )
