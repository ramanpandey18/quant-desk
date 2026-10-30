from __future__ import annotations

import email.utils
import hashlib
import html
import logging
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from quant_desk.context.client import ContextClient
from quant_desk.context.config import RssFeedConfig
from quant_desk.models import NewsItem

logger = logging.getLogger(__name__)


def _first_child_text(element: ET.Element, local_names: set[str]) -> str:
    for child in element:
        local = child.tag.rsplit("}", 1)[-1]
        if local not in local_names:
            continue
        text = "".join(child.itertext()).strip()
        if text:
            return text
        href = child.get("href")
        if href:
            return href.strip()
    return ""


def _clean_text(value: str, *, limit: int = 1000) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    value = html.unescape(value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit]


def parse_feed_date(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except (TypeError, ValueError):
        pass
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except ValueError:
        return None


def _item_id(source: str, guid: str, link: str, title: str) -> str:
    raw = f"{source}:{guid or link or title}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def parse_rss(xml_text: str, feed: RssFeedConfig) -> list[NewsItem]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"invalid RSS/Atom XML for {feed.name}") from exc

    if root.tag.rsplit("}", 1)[-1] == "feed":
        entries = [child for child in root if child.tag.rsplit("}", 1)[-1] == "entry"]
    else:
        channel = next(
            (child for child in root if child.tag.rsplit("}", 1)[-1] == "channel"),
            None,
        )
        container = channel if channel is not None else root
        entries = [child for child in container if child.tag.rsplit("}", 1)[-1] == "item"]

    by_id: dict[str, NewsItem] = {}
    for entry in entries:
        title = _clean_text(
            _first_child_text(entry, {"title"}),
            limit=300,
        )
        if not title:
            continue
        link = _first_child_text(entry, {"link"})
        guid = _first_child_text(entry, {"guid", "id"})
        summary = _clean_text(
            _first_child_text(entry, {"description", "summary", "content", "encoded"}),
        )
        published_raw = _first_child_text(
            entry,
            {"pubDate", "published", "updated", "date"},
        )
        published_at = parse_feed_date(published_raw)
        item_id = _item_id(feed.name, guid, link, title)
        by_id[item_id] = NewsItem(
            item_id=item_id,
            source=feed.name,
            title=title,
            link=link,
            published_at=published_at,
            summary=summary or None,
        )

    return sorted(
        by_id.values(),
        key=lambda item: item.published_at or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )


def fetch_rss(client: ContextClient, feed: RssFeedConfig) -> list[NewsItem]:
    return parse_rss(client.get_text(feed.url), feed)
