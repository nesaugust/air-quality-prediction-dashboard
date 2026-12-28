"""Load, validate and prepare hourly air-quality readings.

`add_time_features` and `FEATURES` are shared by training and the Streamlit app.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "global_urban_smog_pm25_hourly.csv"
TARGET = "PM2_5_ug_m3"

POLLUTANTS = [
    "PM10_ug_m3",
    "Carbon_Monoxide_ug_m3",
    "Nitrogen_Dioxide_ug_m3",
    "Ozone_ug_m3",
    "Dust_ug_m3",
    "UV_Index",
]
# European_AQI and Hazardous_Event are excluded: the index is calculated from
# PM2.5 (among others), so using it would leak the answer into the inputs.
FEATURES = POLLUTANTS + ["Hour", "Month"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Timestamp"])


def validate(df: pd.DataFrame) -> dict[str, bool]:
    """Return every data-quality check with a pass/fail result."""
    required = {
        "Timestamp", "City", "Latitude", "Longitude", TARGET,
        "European_AQI", "Hazardous_Event", *POLLUTANTS,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    hours = int((df["Timestamp"].max() - df["Timestamp"].min()) / pd.Timedelta(hours=1)) + 1
    return {
        "one row per city and hour": not df.duplicated(["City", "Timestamp"]).any(),
        "every city covers every hour": bool((df.groupby("City").size() == hours).all()),
        "PM2.5 is never missing": bool(df[TARGET].notna().all()),
        "missing readings are below 0.1%": bool(df.isna().mean().max() < 0.001),
        "pollutant readings are not negative": bool((df[[TARGET, *POLLUTANTS]].min() >= 0).all()),
        "PM2.5 exceeds PM10 in fewer than 0.1% of rows": bool(
            (df[TARGET] > df["PM10_ug_m3"]).mean() < 0.001
        ),
        "coordinates are valid": bool(
            df["Latitude"].between(-90, 90).all() and df["Longitude"].between(-180, 180).all()
        ),
        "Hazardous_Event means European_AQI above 100": bool(
            ((df["European_AQI"] > 100).astype(int) == df["Hazardous_Event"]).all()
        ),
    }


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(Hour=df["Timestamp"].dt.hour, Month=df["Timestamp"].dt.month)


def load_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    """Rows usable for modelling: every input present.

    Drops 26 of 254,736 rows. All are missing PM10 during hazardous episodes, and
    one holds the highest PM2.5 in the data, so the dashboard still displays them.
    """
    return add_time_features(load_raw(path).dropna().reset_index(drop=True))
