"""
train.py — Huấn luyện model triển khai API (random_forest_300).

Output:
- model/rf_model.joblib
- model/rf_model_meta.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.clean import FEATURES, TARGET, load_and_clean_data  # noqa: E402

MODEL_PATH = Path(__file__).parent / "rf_model.joblib"
META_PATH = Path(__file__).parent / "rf_model_meta.json"


def main() -> None:
    df = load_and_clean_data()
    x = df[FEATURES].values
    y = df[TARGET].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(x_train, y_train)

    pred_test = model.predict(x_test)
    mae = float(mean_absolute_error(y_test, pred_test))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
    r2 = float(r2_score(y_test, pred_test))

    # Fit lại trên full dữ liệu để phục vụ inference.
    model.fit(x, y)
    joblib.dump(model, MODEL_PATH)

    meta = {
        "model_name": "random_forest_300",
        "feature_names": FEATURES,
        "n_samples": int(len(df)),
        "metrics_test": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
        },
        "note": "Data cleaned via data/clean.py then trained with RandomForestRegressor.",
    }
    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Samples: {len(df)}")
    print("Model  : random_forest_300")
    print(f"  R2(test): {r2:.4f}")
    print(f"  MAE(test): {mae:,.0f} VND")
    print(f"  RMSE(test): {rmse:,.0f} VND")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved meta : {META_PATH}")


if __name__ == "__main__":
    main()
