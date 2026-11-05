from __future__ import annotations

import logging
from datetime import datetime

from quant_desk.http import DeltaClient
from quant_desk.ingestion.delta import (
    _fetch_paginated,
    normalize_candles,
    normalize_funding_rates,
    normalize_open_interest_rows,
)
from quant_desk.models import Candle, FundingRate, OpenInterest

logger = logging.getLogger(__name__)


def fetch_candles_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int = 4000,
    max_pages: int = 1000,
) -> list[Candle]:
    return _fetch_paginated(
        client,
        symbol=symbol,
        resolution=resolution,
        start=start,
        end=end,
        page_limit=page_limit,
        max_pages=max_pages,
        normalize=normalize_candles,
        get_ts=lambda candle: candle.ts,
    )


def fetch_funding_history_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int = 4000,
    max_pages: int = 1000,
    request_symbol: str | None = None,
) -> list[FundingRate]:
    return _fetch_paginated(
        client,
        symbol=symbol,
        request_symbol=request_symbol,
        resolution=resolution,
        start=start,
        end=end,
        page_limit=page_limit,
        max_pages=max_pages,
        normalize=normalize_funding_rates,
        get_ts=lambda rate: rate.ts,
    )


def fetch_open_interest_history_paginated(
    client: DeltaClient,
    *,
    symbol: str,
    resolution: str,
    start: datetime,
    end: datetime,
    page_limit: int = 4000,
    max_pages: int = 1000,
    request_symbol: str | None = None,
) -> list[OpenInterest]:
    return _fetch_paginated(
        client,
        symbol=symbol,
        request_symbol=request_symbol,
        resolution=resolution,
        start=start,
        end=end,
        page_limit=page_limit,
        max_pages=max_pages,
        normalize=normalize_open_interest_rows,
        get_ts=lambda point: point.ts,
    )
