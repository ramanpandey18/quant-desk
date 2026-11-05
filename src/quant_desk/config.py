from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from quant_desk.constants import SUPPORTED_RESOLUTIONS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QUANT_DESK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    delta_base_url: str = "https://api.india.delta.exchange"
    delta_timeout_seconds: float = 20.0
    delta_max_retries: int = 4
    delta_request_pause_seconds: float = 0.15
    delta_page_limit: int = 4000
    context_config_path: Path = Path("configs/context.yaml")
    fallback_config_path: Path = Path("configs/fallback.yaml")
    context_timeout_seconds: float = 30.0
    context_max_retries: int = 3
    context_request_pause_seconds: float = 0.2
    log_level: str = "INFO"
    user_agent: str = "quant-desk/0.2.0"
    telegram_api_base_url: str = "https://api.telegram.org"
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    telegram_timeout_seconds: float = 20.0

    @field_validator("delta_base_url")
    @classmethod
    def _strip_base_url(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "quant_desk.duckdb"

    @property
    def parquet_dir(self) -> Path:
        return self.data_dir / "parquet"

    def prepare_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class SymbolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    asset: str
    tier: Literal["A", "B", "C"]
    role: str
    max_equity_pct: float = Field(gt=0, le=100)
    notes: str = ""
    enabled: bool = True
    venue: str = ""


class UniverseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    venue: str = "delta_india"
    timeframes: list[str] = Field(default_factory=lambda: ["4h", "1d"])
    symbols: list[SymbolConfig]

    @field_validator("symbols")
    @classmethod
    def _unique_symbols(cls, value: list[SymbolConfig]) -> list[SymbolConfig]:
        names = [item.symbol for item in value]
        if len(names) != len(set(names)):
            raise ValueError("universe contains duplicate symbols")
        return value

    @field_validator("timeframes")
    @classmethod
    def _supported_timeframes(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one timeframe is required")
        unknown = sorted(set(value) - SUPPORTED_RESOLUTIONS)
        if unknown:
            raise ValueError(f"unsupported timeframes: {unknown}")
        return value

    @property
    def enabled_symbols(self) -> list[SymbolConfig]:
        return [item for item in self.symbols if item.enabled]

    @property
    def symbol_names(self) -> list[str]:
        return [item.symbol for item in self.enabled_symbols]

    def symbols_for_venue(self, venue: str) -> list[SymbolConfig]:
        return [item for item in self.enabled_symbols if item.venue == venue]


def load_universe(path: Path | str) -> UniverseConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"universe file must contain a mapping: {path}")
    return UniverseConfig.model_validate(payload)


class FallbackSymbolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    yahoo: str
    asset: str
    note: str = ""


class FallbackConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = "yahoo"
    symbols: list[FallbackSymbolConfig]

    @field_validator("symbols")
    @classmethod
    def _unique_symbols(cls, value: list[FallbackSymbolConfig]) -> list[FallbackSymbolConfig]:
        names = [item.symbol for item in value]
        if len(names) != len(set(names)):
            raise ValueError("fallback config contains duplicate symbols")
        return value

    @property
    def symbol_names(self) -> list[str]:
        return [item.symbol for item in self.symbols]


def load_fallback_config(path: Path | str) -> FallbackConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"fallback config must contain a mapping: {path}")
    return FallbackConfig.model_validate(payload)
