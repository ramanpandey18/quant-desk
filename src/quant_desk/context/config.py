from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class FredSeriesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    category: str = "macro"


class DefiLlamaProtocolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str
    asset: str
    metrics: list[Literal["tvl", "fees"]] = Field(default_factory=lambda: ["tvl", "fees"])


class RssFeedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    url: str


class FearGreedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True


class ContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fred: list[FredSeriesConfig] = Field(default_factory=list)
    defillama: list[DefiLlamaProtocolConfig] = Field(default_factory=list)
    rss: list[RssFeedConfig] = Field(default_factory=list)
    fear_greed: FearGreedConfig = Field(default_factory=FearGreedConfig)

    @field_validator("fred")
    @classmethod
    def _unique_fred_ids(cls, value: list[FredSeriesConfig]) -> list[FredSeriesConfig]:
        ids = [item.id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("context config contains duplicate FRED series")
        return value

    @field_validator("defillama")
    @classmethod
    def _unique_protocols(
        cls,
        value: list[DefiLlamaProtocolConfig],
    ) -> list[DefiLlamaProtocolConfig]:
        slugs = [item.slug for item in value]
        if len(slugs) != len(set(slugs)):
            raise ValueError("context config contains duplicate DeFiLlama protocols")
        return value

    @field_validator("rss")
    @classmethod
    def _unique_feeds(cls, value: list[RssFeedConfig]) -> list[RssFeedConfig]:
        names = [item.name for item in value]
        if len(names) != len(set(names)):
            raise ValueError("context config contains duplicate RSS feed names")
        return value

    @property
    def fred_ids(self) -> list[str]:
        return [item.id for item in self.fred]

    @property
    def protocol_slugs(self) -> list[str]:
        return [item.slug for item in self.defillama]

    @property
    def feed_names(self) -> list[str]:
        return [item.name for item in self.rss]


def load_context_config(path: Path | str) -> ContextConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"context config must contain a mapping: {path}")
    return ContextConfig.model_validate(payload)
