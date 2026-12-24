import logging
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    app_env: Literal['development', 'test', 'production'] = 'production'
    database_path: Path = Path(__file__).resolve().parent.parent / 'data' / 'app.db'
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_provider: str = "local"
    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "local-nlp"
    jwt_secret: str = "change-me-in-production-use-a-long-random-string"
    jwt_expire_minutes: int = Field(default=480, ge=1, le=1440)
    default_admin_password: str = "admin123"
    # One-shot recovery: when set (>=12 chars), the `admin` password is reset
    # to this value once per distinct value. Remove the secret after logging in.
    admin_reset_password: str = ""
    # Scheduled SQLite snapshots. Empty backup_dir = "<database dir>/backups",
    # which on HF is inside the mounted private bucket. Auto-runs only in production.
    backup_dir: str = ""
    backup_enabled: bool | None = None
    backup_keep_daily: int = Field(default=14, ge=1, le=365)
    backup_keep_weekly: int = Field(default=8, ge=0, le=104)
    backup_keep_manual: int = Field(default=10, ge=1, le=100)
    # Small language model served by llama.cpp on localhost. Empty = disabled.
    # With a server binary and model path the app starts it; otherwise it only connects.
    slm_base_url: str = ""
    slm_server_bin: str = ""
    slm_model_path: str = ""
    slm_model_name: str = ""
    slm_threads: int = Field(default=2, ge=1, le=64)
    cors_origins: str ="http://localhost:5173,https://dong-wei-yang.github.io,https://kevin19830331-ml-dl-viz-api.hf.space"

    model_config = {"env_file": ".env"}

    @model_validator(mode='after')
    def validate_production_security(self):
        if self.app_env == 'production' and (
            len(self.jwt_secret) < 32
            or self.jwt_secret == 'change-me-in-production-use-a-long-random-string'
        ):
            raise ValueError('Production requires JWT_SECRET with at least 32 characters; default secrets are forbidden')
        return self


settings = Settings()

if settings.jwt_secret == "change-me-in-production-use-a-long-random-string":
    logger.warning("JWT_SECRET is using default value. Set JWT_SECRET in .env for production.")
