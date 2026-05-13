"""
train_tuning.py - So sánh nhiều mô hình để chọn baseline tốt nhất.

Output:
- model/model_benchmark.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.clean import FEATURES, TARGET, load_and_clean_data  # noqa: E402

OUT_PATH = Path(__file__).parent / "model_benchmark.json"


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    df = load_and_clean_data()

    x = df[FEATURES].values
    y = df[TARGET].values

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    models = {
        "linear_regression": LinearRegression(),
        "ridge_alpha_1": Ridge(alpha=1.0, random_state=42),
        "ridge_alpha_10": Ridge(alpha=10.0, random_state=42),
        "random_forest_300": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        results[name] = metric_dict(y_test, pred)

    best_name = max(results, key=lambda k: results[k]["r2"])
    out = {
        "n_samples": int(len(df)),
        "features": FEATURES,
        "test_size": len(y_test),
        "results": results,
        "best_model_by_r2": best_name,
    }
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Benchmark results:")
    for name, m in results.items():
        print(f"- {name:20s} | MAE={m['mae']:,.0f} | RMSE={m['rmse']:,.0f} | R2={m['r2']:.4f}")
    print(f"\nBest by R2: {best_name}")
    print(f"Saved benchmark to: {OUT_PATH}")


if __name__ == "__main__":
    main()

