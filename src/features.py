"""Select and assemble the feature set used for modeling.

We deliberately leave origin_station / destination_station / trip_id / route_id
out: with 50 stations and 20 routes spread across only 2000 trips, one-hot
encoding them would add ~120 sparse columns the models could use to memorize
individual trips rather than learning weather/event effects, which is the
thing this project is actually about.
"""

import pandas as pd

TARGET = "actual_arrival_delay_min"

NUMERIC_FEATURES = [
    "temperature_C",
    "humidity_percent",
    "wind_speed_kmh",
    "precipitation_mm",
    "event_attendance_est",
    "traffic_congestion_index",
    "hour",
]

CATEGORICAL_FEATURES = [
    "transport_type",
    "weather_condition",
    "event_type",
    "season",
]

BINARY_FEATURES = [
    "holiday",
    "peak_hour",
    "weekday",
    "is_weekend",
    "has_event",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def build_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].copy()
    return X, y
