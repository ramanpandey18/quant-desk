from __future__ import annotations

import csv
import io
import json
import logging
from datetime import date

from quant_desk.context.client import ContextClient
from quant_desk.context.config import FredSeriesConfig
from quant_desk.models import ContextPoint

logger = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def parse_fred_csv(
    csv_text: str,
    series: FredSeriesConfig,
) -> list[ContextPoint]:
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return []

    fieldnames = [name.lstrip("\ufeff").strip() for name in reader.fieldnames if name]
    if not fieldnames:
        return []
    date_column = "observation_date" if "observation_date" in fieldnames else fieldnames[0]
    value_column = series.id if series.id in fieldnames else fieldnames[-1]

    by_date: dict[date, ContextPoint] = {}
    for row in reader:
        raw_date = (row.get(date_column) or "").strip()
        raw_value = (row.get(value_column) or "").strip()
        if not raw_date or raw_value in {"", ".", "NA", "NaN"}:
            continue
        try:
            observation_date = date.fromisoformat(raw_date)
            value = float(raw_value)
        except ValueError:
            logger.warning("skipping invalid FRED row for %s: %s", series.id, row)
            continue
        by_date[observation_date] = ContextPoint(
            series_id=f"fred:{series.id}",
            category=series.category,
            observation_date=observation_date,
            value=value,
            source="fred",
            metadata=json.dumps(
                {"series_id": series.id, "name": series.name},
                sort_keys=True,
            ),
        )
    return sorted(by_date.values(), key=lambda point: point.observation_date)


def fetch_fred_series(client: ContextClient, series: FredSeriesConfig) -> list[ContextPoint]:
    csv_text = client.get_text(FRED_CSV_URL, params={"id": series.id})
    return parse_fred_csv(csv_text, series)
