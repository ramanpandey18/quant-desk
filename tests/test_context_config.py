from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from quant_desk.context.config import ContextConfig, load_context_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_project_context_config() -> None:
    config = load_context_config(ROOT / "configs" / "context.yaml")
    assert len(config.fred) == 10
    assert "DTWEXBGS" in config.fred_ids
    assert config.protocol_slugs == ["aave", "uniswap"]
    assert config.feed_names == ["CoinDesk", "Cointelegraph", "Decrypt", "MarketWatch"]
    assert config.fear_greed.enabled is True


def test_duplicate_fred_series_rejected() -> None:
    with pytest.raises(ValidationError):
        ContextConfig.model_validate(
            {
                "fred": [
                    {"id": "DGS10", "name": "10y"},
                    {"id": "DGS10", "name": "10y duplicate"},
                ]
            }
        )
