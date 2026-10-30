from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from typing import Any

from quant_desk.context.client import ContextClient
from quant_desk.models import ContextPoint

logger = logging.getLogger(__name__)

FEAR_GREED_URL = "https://api.alternative.me/fng/"


def parse_fear_greed(payload: dict[str, Any]) -> list[ContextPoint]:
    by_date: dict[date, ContextPoint] = {}
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        try:
            observation_date = datetime.fromtimestamp(
                int(item["timestamp"]),
                tz=UTC,
            ).date()
            value = float(item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        classification = str(item.get("value_classification") or "")
        by_date[observation_date] = ContextPoint(
            series_id="fear_greed",
            category="sentiment",
            observation_date=observation_date,
            value=value,
            source="alternative_me",
            metadata=json.dumps({"classification": classification}, sort_keys=True),
        )
    return sorted(by_date.values(), key=lambda point: point.observation_date)


def fetch_fear_greed(client: ContextClient) -> list[ContextPoint]:
    payload = client.get_json(FEAR_GREED_URL, params={"limit": 0, "format": "json"})
    if not isinstance(payload, dict):
        logger.warning("unexpected Fear & Greed payload")
        return []
    return parse_fear_greed(payload)
