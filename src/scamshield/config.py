"""All settings come from environment variables or .env. Nothing secret lives in code."""

import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="SCAMSHIELD_", extra="ignore")

    telegram_token: SecretStr | None = None
    admin_ids: str = ""  # comma-separated Telegram user ids allowed to use /stats
    hash_secret: SecretStr | None = None
    api_key: SecretStr | None = None  # when set, callers must send it as X-API-Key

    db_path: Path = Path("var/scamshield.db")
    model_path: Path = Path("models/baseline.joblib")

    max_chars: int = Field(default=4000, ge=100, le=20000)
    rate_limit: int = Field(default=20, ge=1)
    rate_window_seconds: int = Field(default=60, ge=1)

    safe_browsing_enabled: bool = False
    safe_browsing_key: SecretStr | None = None

    @property
    def admins(self) -> frozenset[int]:
        return frozenset(int(x) for x in self.admin_ids.split(",") if x.strip())

    def hash_key(self) -> bytes:
        if self.hash_secret and self.hash_secret.get_secret_value():
            return self.hash_secret.get_secret_value().encode()
        log.warning("SCAMSHIELD_HASH_SECRET is not set: user counts will reset on every restart.")
        return secrets.token_bytes(32)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # httpx logs full URLs at INFO, and Telegram URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
