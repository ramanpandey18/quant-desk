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
        user_agent: str = "quant-desk/0.2.0",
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


class BinanceClient:
    def __init__(
        self,
        base_url: str = "https://fapi.binance.com",
        *,
        timeout_seconds: float = 20.0,
        max_retries: int = 4,
        pause_seconds: float = 0.15,
        user_agent: str = "quant-desk/0.2.0",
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

    def __enter__(self) -> BinanceClient:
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
                    f"Binance returned HTTP {response.status_code} for {path}",
                    status_code=response.status_code,
                )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(float(retry_after), 30.0))
                continue

            if response.status_code >= 400:
                raise DeltaAPIError(
                    f"Binance returned HTTP {response.status_code} for {path}: {response.text[:300]}",
                    status_code=response.status_code,
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise DeltaAPIError(f"invalid JSON from Binance for {path}") from exc

            time.sleep(self.pause_seconds)
            return payload

        raise DeltaAPIError(f"Binance request failed after retries for {path}: {last_error}")

    def get_candles(
        self,
        symbol: str,
        resolution: str,
        start: int,
        end: int,
    ) -> list[dict[str, Any]]:
        payload = self._request(
            "/fapi/v1/klines",
            params={
                "symbol": symbol,
                "interval": resolution,
                "startTime": start,
                "endTime": end,
                "limit": 1000,
            },
        )
        if not isinstance(payload, list):
            raise DeltaAPIError(f"Binance candles response for {symbol} is not a list")

        rows: list[dict[str, Any]] = []
        for raw in payload:
            rows.append(
                {
                    "time": int(raw[0]),
                    "open": float(raw[1]),
                    "high": float(raw[2]),
                    "low": float(raw[3]),
                    "close": float(raw[4]),
                    "volume": float(raw[5]),
                }
            )
        return rows

    def get_funding_rates(self, symbol: str, limit: int = 100) -> list[dict[str, Any]]:
        payload = self._request("/fapi/v1/fundingRate", params={"symbol": symbol, "limit": limit})
        if not isinstance(payload, list):
            raise DeltaAPIError(f"Binance funding response for {symbol} is not a list")

        rows: list[dict[str, Any]] = []
        for item in payload:
            rows.append({"time": int(item["fundingTime"]), "close": float(item["fundingRate"])})
        return rows

    def get_open_interest(self, symbol: str) -> dict[str, Any]:
        payload = self._request("/futures/openInterest", params={"symbol": symbol})
        if not isinstance(payload, dict):
            raise DeltaAPIError(f"Binance open interest response for {symbol} is not an object")
        return payload


class CoinbaseClient:
    def __init__(
        self,
        base_url: str = "https://api.exchange.coinbase.com",
        *,
        timeout_seconds: float = 20.0,
        max_retries: int = 4,
        pause_seconds: float = 0.15,
        user_agent: str = "quant-desk/0.2.0",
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

    def __enter__(self) -> CoinbaseClient:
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
                    f"Coinbase returned HTTP {response.status_code} for {path}",
                    status_code=response.status_code,
                )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(float(retry_after), 30.0))
                continue

            if response.status_code >= 400:
                raise DeltaAPIError(
                    f"Coinbase returned HTTP {response.status_code} for {path}: {response.text[:300]}",
                    status_code=response.status_code,
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise DeltaAPIError(f"invalid JSON from Coinbase for {path}") from exc

            time.sleep(self.pause_seconds)
            return payload

        raise DeltaAPIError(f"Coinbase request failed after retries for {path}: {last_error}")

    def get_candles(
        self,
        product_id: str,
        granularity_seconds: int,
        start: int,
        end: int,
    ) -> list[dict[str, Any]]:
        payload = self._request(
            f"/products/{product_id}/candles",
            params={
                "granularity": str(granularity_seconds),
                "start": str(start),
                "end": str(end),
            },
        )
        if not isinstance(payload, list):
            raise DeltaAPIError(f"Coinbase candles response for {product_id} is not a list")

        rows: list[dict[str, Any]] = []
        for bucket in payload:
            rows.append(
                {
                    "time": int(bucket[0]),
                    "low": float(bucket[1]),
                    "high": float(bucket[2]),
                    "open": float(bucket[3]),
                    "close": float(bucket[4]),
                    "volume": float(bucket[5]) if len(bucket) > 5 else 0.0,
                }
            )
        return rows
