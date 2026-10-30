from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from typing import Any

from quant_desk.context.client import ContextClient
from quant_desk.context.config import DefiLlamaProtocolConfig
from quant_desk.models import ContextPoint

logger = logging.getLogger(__name__)

TVL_URL = "https://api.llama.fi/protocol/{slug}"
FEES_URL = "https://api.llama.fi/summary/fees/{slug}"


def _to_date(timestamp: object) -> date:
    value = int(float(timestamp))
    if value > 10_000_000_000:
        value //= 1000
    return datetime.fromtimestamp(value, tz=UTC).date()


def parse_tvl(payload: dict[str, Any], protocol: DefiLlamaProtocolConfig) -> list[ContextPoint]:
    by_date: dict[date, ContextPoint] = {}
    for point in payload.get("tvl") or []:
        if not isinstance(point, dict):
            continue
        try:
            observation_date = _to_date(point["date"])
            value = float(point["totalLiquidityUSD"])
        except (KeyError, TypeError, ValueError):
            continue
        by_date[observation_date] = ContextPoint(
            series_id=f"defillama:{protocol.slug}:tvl",
            category="defi",
            observation_date=observation_date,
            value=value,
            source="defillama",
            metadata=json.dumps(
                {"slug": protocol.slug, "asset": protocol.asset, "metric": "tvl"},
                sort_keys=True,
            ),
        )
    return sorted(by_date.values(), key=lambda item: item.observation_date)


def parse_fees(payload: dict[str, Any], protocol: DefiLlamaProtocolConfig) -> list[ContextPoint]:
    by_date: dict[date, ContextPoint] = {}
    for point in payload.get("totalDataChart") or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            observation_date = _to_date(point[0])
            value = float(point[1])
        except (TypeError, ValueError):
            continue
        by_date[observation_date] = ContextPoint(
            series_id=f"defillama:{protocol.slug}:fees",
            category="defi",
            observation_date=observation_date,
            value=value,
            source="defillama",
            metadata=json.dumps(
                {"slug": protocol.slug, "asset": protocol.asset, "metric": "fees"},
                sort_keys=True,
            ),
        )
    return sorted(by_date.values(), key=lambda item: item.observation_date)


def fetch_tvl(client: ContextClient, protocol: DefiLlamaProtocolConfig) -> list[ContextPoint]:
    payload = client.get_json(TVL_URL.format(slug=protocol.slug))
    if not isinstance(payload, dict):
        logger.warning("unexpected DeFiLlama TVL payload for %s", protocol.slug)
        return []
    return parse_tvl(payload, protocol)


def fetch_fees(client: ContextClient, protocol: DefiLlamaProtocolConfig) -> list[ContextPoint]:
    payload = client.get_json(
        FEES_URL.format(slug=protocol.slug),
        params={"dataType": "dailyFees"},
    )
    if not isinstance(payload, dict):
        logger.warning("unexpected DeFiLlama fees payload for %s", protocol.slug)
        return []
    return parse_fees(payload, protocol)
