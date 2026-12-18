from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
MODELS_DIR = BASE_DIR / "models"

SEASON_MAP = {
    1: "Semi (Spring)",
    2: "Panas (Summer)",
    3: "Gugur (Fall)",
    4: "Dingin (Winter)",
}

WEATHER_MAP = {
    1: "Cerah / Berawan Ringan",
    2: "Berkabut / Mendung",
    3: "Hujan Ringan / Salju",
    4: "Hujan Lebat / Badai",
}

DAY_MAP = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

WORKINGDAY_MAP = {
    0: "Akhir Pekan / Libur",
    1: "Hari Kerja",
}

REQUIRED_RAW_COLS = [
    "datetime",
    "season",
    "holiday",
    "workingday",
    "weather",
    "temp",
    "atemp",
    "humidity",
    "windspeed",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ekstraksi fitur temporal, cyclic encoding, flag windspeed=0, dan cegah data leakage."""
    data = df.copy()
    dt = pd.to_datetime(data["datetime"])
    data["year"] = dt.dt.year
    data["month"] = dt.dt.month
    data["day"] = dt.dt.day
    data["dayofweek"] = dt.dt.dayofweek
    data["hour"] = dt.dt.hour

    # Cyclic encoding untuk menangkap siklus 24 jam (Pekan 1 Kel. 12)
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24.0)

    # Anomali sensor: windspeed == 0 ditandai flag biner lalu diubah NaN untuk KNNImputer
    data["wind_is_missing"] = (data["windspeed"] == 0).astype(int)
    data["windspeed"] = data["windspeed"].replace(0.0, np.nan)

    # Hapus kolom identitas / sub-target penyebab kebocoran data
    drop_cols = [c for c in ["datetime", "casual", "registered", "count"] if c in data.columns]
    return data.drop(columns=drop_cols)


def enrich_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom waktu dan label deskriptif untuk visualisasi EDA."""
    eda = df.copy()
    dt = pd.to_datetime(eda["datetime"])
    eda["year"] = dt.dt.year
    eda["month"] = dt.dt.month
    eda["day"] = dt.dt.day
    eda["dayofweek"] = dt.dt.dayofweek
    eda["hour"] = dt.dt.hour
    eda["season_label"] = eda["season"].map(SEASON_MAP)
    eda["weather_label"] = eda["weather"].map(WEATHER_MAP)
    eda["day_label"] = eda["dayofweek"].map(DAY_MAP)
    eda["workingday_label"] = eda["workingday"].map(WORKINGDAY_MAP)
    return eda