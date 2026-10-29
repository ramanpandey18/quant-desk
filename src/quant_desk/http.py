from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class DeltaAPIError(RuntimeError):
    """Raised when Delta returns an error or cannot be reached."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class DeltaClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 20.0,
        max_retries: int = 4,
        pause_seconds: float = 0.15,
        user_agent: str = "quant-desk/0.1.0",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.pause_seconds = pause_seconds
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds),
            headers={"Accept": "application/json", "User-Agent": user_agent},
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> DeltaClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(self, path: str, params: dict[str, Any] | None = None) -> Any:
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                delay = min(2**attempt * 0.5, 15.0)
                logger.warning("retrying %s in %.1fs (attempt %d)", path, delay, attempt + 1)
                time.sleep(delay)

            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                last_error = exc
                logger.warning("transport error for %s: %s", path, exc)
                continue

            if response.status_code == 429 or response.status_code >= 500:
                last_error = DeltaAPIError(
                    f"Delta returned HTTP {response.status_code} for {path}",
                    status_code=response.status_code,
                )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(float(retry_after), 30.0))
                continue

            if response.status_code >= 400:
                raise DeltaAPIError(
                    f"Delta returned HTTP {response.status_code} for {path}: {response.text[:300]}",
                    status_code=response.status_code,
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise DeltaAPIError(f"invalid JSON from Delta for {path}") from exc

            if not isinstance(payload, dict):
                raise DeltaAPIError(f"unexpected Delta payload for {path}")

            if payload.get("success") is False:
                raise DeltaAPIError(f"Delta API error for {path}: {payload.get('error')}")

            if "result" not in payload:
                raise DeltaAPIError(f"Delta payload missing result for {path}")

            time.sleep(self.pause_seconds)
            return payload["result"]

        raise DeltaAPIError(f"Delta request failed after retries for {path}: {last_error}")

    def get_products(
        self,
        *,
        contract_types: str | None = "perpetual_futures",
        states: str | None = "live",
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if contract_types:
            params["contract_types"] = contract_types
        if states:
            params["states"] = states
        result = self._request("/v2/products", params=params)
        if not isinstance(result, list):
            raise DeltaAPIError("Delta products response is not a list")
        return result

    def get_product(self, symbol: str) -> dict[str, Any]:
        result = self._request(f"/v2/products/{symbol}")
        if not isinstance(result, dict):
            raise DeltaAPIError(f"Delta product response for {symbol} is not an object")
        return result

    def get_ticker(self, symbol: str) -> dict[str, Any]:
        result = self._request(f"/v2/tickers/{symbol}")
        if not isinstance(result, dict):
            raise DeltaAPIError(f"Delta ticker response for {symbol} is not an object")
        return result

    def get_candles(
        self,
        symbol: str,
        resolution: str,
        start: int,
        end: int,
    ) -> list[dict[str, Any]]:
        result = self._request(
            "/v2/history/candles",
            params={
                "resolution": resolution,
                "symbol": symbol,
                "start": start,
                "end": end,
            },
        )
        if not isinstance(result, list):
            raise DeltaAPIError(f"Delta candles response for {symbol} is not a list")
        return result
