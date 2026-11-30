"""Kiểu biểu đồ thống nhất cho báo cáo (PNG nền trắng để dán vào Word).

Quy tắc: thứ tự màu cố định theo thực thể (không theo hạng), 1 trục y, lưới mờ, nét mảnh,
có chú giải khi >= 2 chuỗi, nhãn số chọn lọc ở đầu thanh.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    })


def color_map(labels: list[str]) -> dict:
    """Gán màu cố định theo thứ tự xuất hiện của thực thể; > 8 thực thể -> các thực thể dư dùng xám."""
    return {lab: (SERIES[i] if i < len(SERIES) else NEUTRAL) for i, lab in enumerate(labels)}


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)
