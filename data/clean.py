"""
clean.py - Làm sạch dữ liệu khảo sát điện.

Chạy trực tiếp:
    python data/clean.py

Output:
    data/survey_data_clean.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
RAW_DATA_PATH = ROOT / "data" / "survey_data.csv"
CLEAN_DATA_PATH = ROOT / "data" / "survey_data_clean.csv"

FEATURES = [
    "loai_nha_enc",
    "dien_tich",
    "tang",
    "so_nguoi",
    "so_may_lanh",
    "so_quat",
    "tu_lanh_enc",
    "binh_nl_enc",
    "gio_may_lanh_num",
]
TARGET = "tien_dien"


def _to_binary(value: object) -> int:
    text = str(value).strip().lower()
    if text in {"1", "co", "có", "yes", "y", "true"}:
        return 1
    return 0


def load_and_clean_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "tu_lanh_enc" not in df.columns and "tu_lanh" in df.columns:
        df["tu_lanh_enc"] = df["tu_lanh"].map(_to_binary)
    if "binh_nl_enc" not in df.columns and "binh_nl" in df.columns:
        df["binh_nl_enc"] = df["binh_nl"].map(_to_binary)

    for col in FEATURES + [TARGET]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[FEATURES + [TARGET]].dropna().copy()

    # Range sanity checks để tránh dữ liệu lỗi đầu vào.
    df["dien_tich"] = df["dien_tich"].clip(lower=5, upper=250)
    df["tang"] = df["tang"].clip(lower=0, upper=60)
    df["so_nguoi"] = df["so_nguoi"].clip(lower=1, upper=15)
    df["so_may_lanh"] = df["so_may_lanh"].clip(lower=0, upper=10)
    df["so_quat"] = df["so_quat"].clip(lower=0, upper=20)
    df["tu_lanh_enc"] = df["tu_lanh_enc"].clip(lower=0, upper=1).round()
    df["binh_nl_enc"] = df["binh_nl_enc"].clip(lower=0, upper=1).round()
    df["gio_may_lanh_num"] = df["gio_may_lanh_num"].clip(lower=0, upper=24)
    df["tien_dien"] = df["tien_dien"].clip(lower=0)

    return df


def main() -> None:
    clean_df = load_and_clean_data()
    clean_df.to_csv(CLEAN_DATA_PATH, index=False, encoding="utf-8")
    print(f"Saved cleaned data to: {CLEAN_DATA_PATH}")
    print(f"Rows after cleaning: {len(clean_df)}")


if __name__ == "__main__":
    main()

