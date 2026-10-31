from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from quant_desk.features import ContextStore, compute_series_features
from quant_desk.models import (
    Candle,
    ContextPoint,
    FeatureValue,
    FundingRate,
    LabelValue,
    OpenInterest,
)
from quant_desk.storage import Storage


def _candle(index: int, close: float) -> Candle:
    return Candle(
        symbol="BTCUSD",
        resolution="1d",
        ts=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index),
        open=close,
        high=close * 1.01,
        low=close * 0.99,
        close=close,
        volume=1000.0 + index,
    )


def _feature_map(features: list[FeatureValue]) -> dict[tuple[datetime, str], float]:
    return {(feature.ts, feature.feature): feature.value for feature in features}


def test_labels_use_only_future_candles() -> None:
    candles = [_candle(index, 100.0 + index) for index in range(10)]
    features, labels = compute_series_features(
        symbol="BTCUSD",
        resolution="1d",
        candles=candles,
        funding=[],
        open_interest=[],
        horizons=(1, 3),
    )

    assert features
    assert len(labels) == 9 + 7
    first = labels[0]
    assert first.ts == candles[0].ts
    assert first.horizon_days == 1
    assert first.forward_return == math.log(101.0 / 100.0)
    assert all(label.ts < candles[-1].ts for label in labels)
    assert any(label.horizon_days == 3 for label in labels)


def test_funding_and_oi_features_align_as_of_bar() -> None:
    candles = [_candle(index, 100.0 + index) for index in range(40)]
    funding = [
        FundingRate(
            symbol="BTCUSD",
            resolution="1d",
            ts=candles[index].ts,
            funding_rate=0.01 if index % 2 == 0 else -0.01,
        )
        for index in range(5, 35)
    ]
    open_interest = [
        OpenInterest(
            symbol="BTCUSD",
            resolution="1d",
            ts=candle.ts,
            open=1000.0 + index * 10,
            high=1000.0 + index * 10,
            low=1000.0 + index * 10,
            close=1000.0 + index * 10,
        )
        for index, candle in enumerate(candles)
    ]

    features, _ = compute_series_features(
        symbol="BTCUSD",
        resolution="1d",
        candles=candles,
        funding=funding,
        open_interest=open_interest,
        horizons=(1,),
    )
    values = _feature_map(features)

    assert (candles[4].ts, "funding_rate") not in values
    assert values[(candles[5].ts, "funding_rate")] == -0.01
    assert values[(candles[10].ts, "oi_change_1d")] == 1100.0 / 1090.0 - 1.0
    assert values[(candles[10].ts, "oi_flush_1d")] == 0.0
    assert values[(candles[10].ts, "oi_build_1d")] == 1100.0 / 1090.0 - 1.0


def test_context_is_lagged_one_day() -> None:
    candles = [_candle(index, 100.0 + index) for index in range(12)]
    context = ContextStore(
        {
            "fred:DTWEXBGS": [
                ContextPoint(
                    series_id="fred:DTWEXBGS",
                    category="macro",
                    observation_date=date(2026, 1, 5),
                    value=100.0,
                    source="fred",
                ),
                ContextPoint(
                    series_id="fred:DTWEXBGS",
                    category="macro",
                    observation_date=date(2026, 1, 10),
                    value=110.0,
                    source="fred",
                ),
            ]
        }
    )

    features, _ = compute_series_features(
        symbol="BTCUSD",
        resolution="1d",
        candles=candles,
        funding=[],
        open_interest=[],
        context=context,
        horizons=(1,),
    )
    values = _feature_map(features)

    assert (datetime(2026, 1, 5, tzinfo=UTC), "dxy") not in values
    assert values[(datetime(2026, 1, 6, tzinfo=UTC), "dxy")] == 100.0
    assert values[(datetime(2026, 1, 11, tzinfo=UTC), "dxy")] == 110.0


def test_feature_and_label_storage_roundtrip(tmp_path: Path) -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    feature = FeatureValue(
        symbol="BTCUSD",
        resolution="1d",
        ts=ts,
        feature="ret_1d",
        value=0.01,
    )
    label = LabelValue(
        symbol="BTCUSD",
        resolution="1d",
        ts=ts,
        horizon_days=1,
        forward_return=0.02,
    )

    with Storage(tmp_path / "test.duckdb") as storage:
        assert storage.upsert_features([feature]) == 1
        assert storage.upsert_labels([label]) == 1
        features = storage.read_features("BTCUSD", "1d")
        labels = storage.read_labels("BTCUSD", "1d")
        assert features[0].feature == "ret_1d"
        assert features[0].value == 0.01
        assert labels[0].horizon_days == 1
        assert labels[0].forward_return == 0.02
        assert storage.feature_coverage()[0]["features"] == 1
        assert storage.label_coverage()[0]["rows"] == 1
