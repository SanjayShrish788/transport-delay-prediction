"""Load the raw Kaggle export and produce a clean, analysis-ready table."""

from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "public_transport_delays.csv"
PROCESSED_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "clean_data.csv"


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = pd.to_datetime(df["time"], format="%H:%M:%S").dt.hour
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

    # event_type is NaN whenever no event was happening near the trip
    df["has_event"] = df["event_type"].notna().astype(int)
    df["event_type"] = df["event_type"].fillna("None")

    # event_attendance_est is 0 whenever there's no event, which is already
    # informative, so we leave it as-is rather than imputing.

    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_clean_data(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    return clean_dataframe(pd.read_csv(raw_path))


def main() -> None:
    df = load_clean_data()
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Cleaned {len(df)} rows -> {PROCESSED_PATH}")
    print(df.dtypes)


if __name__ == "__main__":
    main()
