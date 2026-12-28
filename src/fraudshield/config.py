"""Central configuration. Every value can be overridden with a FRAUDSHIELD_* env var."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings shared by the pipeline, the API and the agent."""

    model_config = SettingsConfigDict(env_prefix="FRAUDSHIELD_", env_file=".env", extra="ignore")

    # Locations
    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    reports_dir: Path = PROJECT_ROOT / "reports"
    frontend_dist: Path = PROJECT_ROOT / "frontend" / "dist"

    # Simulation (the defaults are the ones behind every published number)
    seed: int = 42
    n_customers: int = 5000
    n_days: int = 120

    # Training
    warmup_days: int = 14  # behavioural history is too thin before this, so rows are dropped
    max_alert_fpr: float = 0.005  # operational cap on the false-positive rate at the alert threshold

    # Investigation agent
    llm_model: str = "claude-opus-5-6"
    llm_effort: str = "medium"
    llm_max_steps: int = 8
    llm_enabled: bool = True

    @property
    def db_path(self) -> Path:
        """SQLite operational store."""
        return self.artifacts_dir / "fraudshield.db"


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()
