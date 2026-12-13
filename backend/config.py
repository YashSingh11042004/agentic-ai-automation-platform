from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Agentic AI Automation Platform"
    app_version: str = "1.0.0"

    anthropic_api_key: str = ""
    agent_model: str = "claude-sonnet-4-6"
    max_agent_steps: int = 20
    human_approval_timeout_seconds: int = 300
    log_dir: str = "agent_runs"
    database_url: str = "sqlite:///./agent_platform.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
