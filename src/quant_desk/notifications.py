from __future__ import annotations

import html
from collections.abc import Sequence

import httpx

from quant_desk.portfolio import Recommendation


def format_recommendations(
    recommendations: Sequence[Recommendation],
    *,
    title: str = "Quant Desk recommendations",
) -> str:
    lines = [f"<b>{html.escape(title)}</b>"]
    if not recommendations:
        lines.append("No trades: thresholds not met.")
        lines.append("Manual execution only.")
        return "\n".join(lines)

    decision = recommendations[0].decision_ts.strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"Decision: {decision}")
    for recommendation in recommendations:
        lines.append("")
        lines.append(
            f"<b>{html.escape(recommendation.symbol)}</b> "
            f"{html.escape(recommendation.side.upper())} "
            f"({html.escape(recommendation.resolution)})"
        )
        lines.append(
            f"Entry {recommendation.entry:.2f} | Stop {recommendation.stop:.2f} | "
            f"Target {recommendation.target:.2f}"
        )
        lines.append(
            f"Notional {recommendation.notional:.2f} "
            f"({recommendation.weight:.2%} of capital) | "
            f"Stop {recommendation.stop_pct:.2%}"
        )
        lines.append(
            f"Expected {recommendation.expected_return:.2%} | "
            f"P(up) {recommendation.probability_up:.1%}"
        )
    lines.append("")
    lines.append("Manual execution only. No orders were placed.")
    return "\n".join(lines)


def send_telegram(
    text: str,
    *,
    bot_token: str | None,
    chat_id: str | None,
    api_base_url: str = "https://api.telegram.org",
    timeout_seconds: float = 20.0,
    client: httpx.Client | None = None,
) -> None:
    if not bot_token or not chat_id:
        raise ValueError("telegram bot token and chat id are required")
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=timeout_seconds)
    try:
        response = client.post(
            f"{api_base_url.rstrip('/')}/bot{bot_token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
        )
        response.raise_for_status()
    finally:
        if owns_client:
            client.close()
