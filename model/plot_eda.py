"""
plot_eda.py - Sinh biểu đồ EDA cho README.

Output:
    assets/dist_tien_dien.png   — Histogram phân phối tiền điện
    assets/correlation.png      — Bar chart tương quan features vs tiền điện

Chạy:
    python model/plot_eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).parent.parent
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.clean import load_and_clean_data  # noqa: E402

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linewidth":   0.8,
    "font.family":      "sans-serif",
    "font.size":        11,
})

ACCENT   = "#58a6ff"   # blue
POSITIVE = "#3fb950"   # green
MUTED    = "#8b949e"   # gray


def plot_distribution(df) -> None:
    """Histogram + KDE của tien_dien."""
    y = df["tien_dien"] / 1_000_000  # đổi sang triệu đồng

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(y, bins=30, color=ACCENT, alpha=0.85, edgecolor="#0d1117", linewidth=0.4)

    # Đường trung bình & trung vị
    mean_val = y.mean()
    median_val = y.median()
    ax.axvline(mean_val,   color="#f78166", linewidth=1.6, linestyle="--", label=f"Mean: {mean_val:.2f}M ₫")
    ax.axvline(median_val, color="#ffa657", linewidth=1.6, linestyle=":",  label=f"Median: {median_val:.2f}M ₫")

    ax.set_title("Phân phối Tiền Điện (tien_dien)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Tiền điện (triệu đồng / tháng)")
    ax.set_ylabel("Số mẫu")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1fM"))
    ax.grid(axis="y", alpha=0.5)
    ax.legend(framealpha=0.2, edgecolor="#30363d")

    # Annotation right-skewed
    ax.text(0.97, 0.92, "Right-skewed →\nphù hợp Random Forest",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=MUTED,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#30363d", alpha=0.8))

    fig.tight_layout()
    out = ASSETS_DIR / "dist_tien_dien.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_correlation(df) -> None:
    """Bar chart tương quan features với tien_dien."""
    numeric = df.select_dtypes(include=[np.number])
    corr = (
        numeric.corr()["tien_dien"]
        .drop("tien_dien")
        .sort_values(ascending=True)
    )

    LABEL_MAP = {
        "loai_nha_enc":     "Loại nhà",
        "dien_tich":        "Diện tích (m²)",
        "tang":             "Tầng",
        "so_nguoi":         "Số người",
        "so_may_lanh":      "Số máy lạnh",
        "so_quat":          "Số quạt",
        "tu_lanh_enc":      "Tủ lạnh",
        "binh_nl_enc":      "Bình nóng lạnh",
        "gio_may_lanh_num": "Giờ máy lạnh/ngày",
    }
    labels = [LABEL_MAP.get(c, c) for c in corr.index]
    colors = [POSITIVE if v >= 0 else "#f78166" for v in corr.values]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, corr.values, color=colors, edgecolor="#0d1117", linewidth=0.4)

    # Value labels
    for bar, val in zip(bars, corr.values):
        ax.text(
            val + (0.005 if val >= 0 else -0.005),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9,
            color=MUTED,
        )

    ax.axvline(0, color="#30363d", linewidth=1)
    ax.set_title("Tương quan Features với Tiền Điện", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Pearson Correlation")
    ax.grid(axis="x", alpha=0.4)
    ax.set_xlim(-0.3, 0.85)

    fig.tight_layout()
    out = ASSETS_DIR / "correlation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main() -> None:
    df = load_and_clean_data()
    plot_distribution(df)
    plot_correlation(df)
    print("Done. Nhúng vào README bằng: ![chart](assets/dist_tien_dien.png)")


if __name__ == "__main__":
    main()
