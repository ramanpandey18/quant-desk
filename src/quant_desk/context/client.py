from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class ContextHTTPError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ContextClient:
    def __init__(
        self,
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        pause_seconds: float = 0.2,
        user_agent: str = "quant-desk/0.2.0",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.pause_seconds = pause_seconds
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
            headers={"Accept": "*/*", "User-Agent": user_agent},
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ContextClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                delay = min(2**attempt * 0.5, 15.0)
                logger.warning("retrying %s in %.1fs (attempt %d)", url, delay, attempt + 1)
                time.sleep(delay)
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError as exc:
                last_error = exc
                logger.warning("transport error for %s: %s", url, exc)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_error = ContextHTTPError(
                    f"HTTP {response.status_code} for {url}",
                    status_code=response.status_code,
                )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(float(retry_after), 30.0))
                continue
            if response.status_code >= 400:
                raise ContextHTTPError(
                    f"HTTP {response.status_code} for {url}: {response.text[:300]}",
                    status_code=response.status_code,
                )
            time.sleep(self.pause_seconds)
            return response
        raise ContextHTTPError(f"request failed after retries for {url}: {last_error}")

    def get_text(self, url: str, params: dict[str, Any] | None = None) -> str:
        return self._get(url, params=params).text

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        response = self._get(url, params=params)
        try:
            return response.json()
        except ValueError as exc:
            raise ContextHTTPError(f"invalid JSON from {url}") from exc
