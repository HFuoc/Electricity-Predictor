"""
eda.py - Exploratory Data Analysis cho bộ dữ liệu tiền điện.

Output:
- model/eda_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT_PATH = Path(__file__).parent / "eda_summary.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.clean import load_and_clean_data  # noqa: E402


def main() -> None:
    df = load_and_clean_data()

    report: dict[str, object] = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().to_dict().items()},
        "target_summary": {},
        "numeric_summary": {},
        "target_correlation": {},
    }

    if "tien_dien" in df.columns:
        y = df["tien_dien"]
        report["target_summary"] = {
            "min": float(y.min()),
            "max": float(y.max()),
            "mean": float(y.mean()),
            "median": float(y.median()),
            "std": float(y.std()),
            "q25": float(y.quantile(0.25)),
            "q75": float(y.quantile(0.75)),
        }

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    report["numeric_summary"] = df[numeric_cols].describe().to_dict() if numeric_cols else {}

    if "tien_dien" in numeric_cols:
        corr = df[numeric_cols].corr(numeric_only=True)["tien_dien"].sort_values(ascending=False)
        report["target_correlation"] = {k: float(v) for k, v in corr.to_dict().items()}

    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved EDA summary to: {OUT_PATH}")


if __name__ == "__main__":
    main()

