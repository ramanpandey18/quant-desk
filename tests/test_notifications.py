from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from quant_desk.notifications import format_recommendations, send_telegram
from quant_desk.portfolio import Recommendation


def _recommendation() -> Recommendation:
    return Recommendation(
        symbol="BTCUSD",
        side="long",
        resolution="1d",
        decision_ts=datetime(2026, 1, 1, 15, 30, tzinfo=UTC),
        entry=100.0,
        stop=96.0,
        target=108.0,
        stop_pct=0.04,
        target_pct=0.08,
        notional=5000.0,
        weight=0.05,
        expected_return=0.02,
        probability_up=0.6,
    )


def test_format_recommendations() -> None:
    text = format_recommendations([_recommendation()])
    assert "BTCUSD" in text
    assert "LONG" in text
    assert "Notional 5000.00" in text
    assert "Manual execution only" in text


def test_format_no_recommendations() -> None:
    text = format_recommendations([])
    assert "No trades" in text
    assert "Manual execution only" in text


def test_send_telegram_posts_message() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = request.read()
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        send_telegram(
            "hello",
            bot_token="token",
            chat_id="chat",
            api_base_url="https://example.test",
            client=client,
        )

    assert str(captured["url"]) == "https://example.test/bottoken/sendMessage"
    assert b'"chat_id":"chat"' in captured["json"]


def test_send_telegram_requires_configuration() -> None:
    with pytest.raises(ValueError, match="required"):
        send_telegram("hello", bot_token=None, chat_id="chat")
