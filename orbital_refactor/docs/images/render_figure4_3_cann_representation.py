from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


OUTPUT_STEM = Path(__file__).resolve().parent / "图4-3_类脑导航状态表征与双状态交互原理"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(
        fname=FONT_BOLD if bold else FONT_REGULAR,
        size=size,
    )


def _round_box(ax, x, y, w, h, text, fill, edge, *, size=13.5, bold=True, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.12",
        facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", color="#172033",
            fontproperties=_font(size, bold=bold), linespacing=1.25,
            zorder=zorder + 1,
        )
    return {"x": x, "y": y, "w": w, "h": h}


def _pt(box, side, offset=0.5):
    if side == "left":
        return box["x"], box["y"] + box["h"] * offset
    if side == "right":
        return box["x"] + box["w"], box["y"] + box["h"] * offset
    if side == "top":
        return box["x"] + box["w"] * offset, box["y"] + box["h"]
    if side == "bottom":
        return box["x"] + box["w"] * offset, box["y"]
    raise ValueError(side)


def _arrow(
    ax, start, end, *, color="#334155", dashed=False,
    connection="arc3,rad=0.0", width=1.55, zorder=2,
):
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=14,
        linewidth=width, linestyle="--" if dashed else "-",
        color=color, connectionstyle=connection,
        shrinkA=2, shrinkB=2, zorder=zorder,
    )
    ax.add_patch(patch)


def _small_label(ax, x, y, text, color="#475569", size=10.5):
    ax.text(
        x, y, text, ha="center", va="center", color=color,
        fontproperties=_font(size, bold=True), zorder=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.8},
    )


def _draw_ring_cann(ax):
    cx, cy, radius = 2.85, 6.35, 1.03
    theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    peak = np.deg2rad(42.0)
    wrapped = np.angle(np.exp(1j * (theta - peak)))
    activity = np.exp(-0.5 * (wrapped / 0.50) ** 2)
    colors = cm.plasma(0.12 + 0.82 * activity)
    ax.add_patch(Circle((cx, cy), radius, facecolor="#faf7ff", edgecolor="#c4b5d9", linewidth=1.2, zorder=3))
    ax.scatter(cx + radius * np.cos(theta), cy + radius * np.sin(theta), s=46 + 92 * activity,
               c=colors, edgecolors="white", linewidths=0.55, zorder=5)
    ax.plot([cx, cx + 0.83 * np.cos(peak)], [cy, cy + 0.83 * np.sin(peak)],
            color="#8557b5", linewidth=2.0, zorder=4)
    ax.add_patch(FancyArrowPatch(
        (cx - 0.55, cy + 0.92), (cx + 0.58, cy + 0.90),
        connectionstyle="arc3,rad=-0.42", arrowstyle="-|>",
        mutation_scale=13, color="#8557b5", linewidth=1.5, zorder=6,
    ))
    ax.text(cx, cy - 0.20, "相位解码", ha="center", va="center",
            color="#475569", fontproperties=_font(10.5, bold=True), zorder=6)
    ax.text(cx + 0.82, cy + 1.02, "Δφ", ha="center", va="center",
            color="#8557b5", fontproperties=_font(11.5, bold=True), zorder=6)
    ax.text(cx + 0.88, cy + 0.62, "活动峰", ha="left", va="center",
            color="#8557b5", fontproperties=_font(10.5, bold=True), zorder=6)


def _draw_rt_activity(ax):
    x0, x1, y0, y1 = 6.35, 9.00, 5.12, 7.72
    grid = np.linspace(-1, 1, 120)
    xx, yy = np.meshgrid(grid, grid)
    z = np.exp(-((xx - 0.24) ** 2 / 0.12 + (yy + 0.12) ** 2 / 0.18))
    ax.imshow(z, extent=(x0, x1, y0, y1), origin="lower", cmap="magma", vmin=0, vmax=1,
              interpolation="bilinear", zorder=3, aspect="auto")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           edgecolor="#64748b", linewidth=1.0, zorder=5))
    for fraction in np.linspace(0.2, 0.8, 4):
        ax.plot([x0 + fraction * (x1 - x0)] * 2, [y0, y1], color="white", alpha=0.20, linewidth=0.6, zorder=4)
        ax.plot([x0, x1], [y0 + fraction * (y1 - y0)] * 2, color="white", alpha=0.20, linewidth=0.6, zorder=4)
    peak_x = x0 + 0.62 * (x1 - x0)
    peak_y = y0 + 0.44 * (y1 - y0)
    ax.scatter([peak_x], [peak_y], marker="x", s=90, linewidths=2.0, color="#22d3ee", zorder=6)
    _arrow(ax, (x0 + 0.42, y0 + 0.40), (peak_x - 0.06, peak_y - 0.05), color="#22d3ee", width=1.4, zorder=6)
    ax.text((x0 + x1) / 2, y0 - 0.22, "沿轨 T", ha="center", va="center",
            color="#475569", fontproperties=_font(10.5, bold=True), zorder=6)
    ax.text(x0 - 0.25, (y0 + y1) / 2, "径向 R", rotation=90, ha="center", va="center",
            color="#475569", fontproperties=_font(10.5, bold=True), zorder=6)
    ax.text(x0 + 0.67, y0 + 0.62, "Δr_R，Δr_T", ha="center", va="center",
            color="#22d3ee", fontproperties=_font(10.5, bold=True), zorder=6)


def _draw_place_activity(ax):
    x0, y0, cell, gap = 11.18, 5.55, 0.42, 0.06
    values = np.array([
        [0.05, 0.08, 0.12, 0.08, 0.04],
        [0.08, 0.18, 0.42, 0.24, 0.08],
        [0.12, 0.45, 1.00, 0.58, 0.16],
        [0.07, 0.22, 0.52, 0.30, 0.10],
        [0.03, 0.07, 0.14, 0.09, 0.04],
    ])
    for row in range(5):
        for col in range(5):
            color = cm.plasma(0.10 + 0.85 * values[row, col])
            ax.add_patch(FancyBboxPatch(
                (x0 + col * (cell + gap), y0 + (4 - row) * (cell + gap)), cell, cell,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor=color, edgecolor="white", linewidth=0.7, zorder=5,
            ))
    ax.text(x0 + 1.16, y0 - 0.30, "方向 + 局部位置联合编码", ha="center", va="center",
            color="#475569", fontproperties=_font(10.4, bold=True), zorder=6)
    pills = (
        ("活动稳定度", 10.43, 1.05),
        ("锚定年龄", 11.58, 1.05),
        ("预测—锚定残差", 12.73, 1.45),
    )
    for text, px, width in pills:
        _round_box(ax, px, 4.72, width, 0.42, text, "#f8fafc", "#cbd5e1", size=9.0, bold=True, zorder=5)


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 9.3), facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.3)
    ax.axis("off")

    # CANN-state mechanism container and its three internal representations.
    container = _round_box(ax, 0.35, 4.10, 15.30, 4.95, "", "#fbf9ff", "#9b7bbd", zorder=1)
    ax.text(8.0, 8.73, "类脑导航状态", ha="center", va="center", color="#5f3f83",
            fontproperties=_font(17, bold=True), zorder=7)

    panels = (
        (0.72, "方向 / 相位表征（Ring CANN）"),
        (5.42, "局部空间表征（RTN平面）"),
        (10.12, "位置活动与质量特征"),
    )
    for x, title in panels:
        _round_box(ax, x, 4.48, 4.32, 3.92, "", "#ffffff", "#d8cce6", zorder=2)
        ax.text(x + 2.16, 8.08, title, ha="center", va="center", color="#172033",
                fontproperties=_font(12.8, bold=True), zorder=7)

    _draw_ring_cann(ax)
    _draw_rt_activity(ax)
    _draw_place_activity(ax)

    probability = _round_box(ax, 0.52, 1.62, 3.05, 0.92, "概率状态与动力学预测\n位置、速度及协方差", "#eaf3ff", "#3979bd", size=13.2)
    quality = _round_box(ax, 4.35, 1.62, 3.25, 0.92, "多模态观测质量评价\n统计一致性 + 类脑连续性", "#fff4df", "#c47a19", size=12.7)
    filtering = _round_box(ax, 8.30, 1.62, 3.05, 0.92, "概率滤波与多模态融合", "#fff4df", "#c47a19", size=13.2)
    posterior = _round_box(ax, 12.08, 1.62, 3.35, 0.92, "可信概率后验\n更新状态与协方差", "#eaf3ff", "#3979bd", size=13.0)
    observations = _round_box(ax, 3.55, 3.08, 2.50, 0.62, "雷达 / 红外 / 光学量测", "#eaf8f0", "#3a8f66", size=11.2)

    _arrow(ax, _pt(probability, "right"), _pt(quality, "left"), color="#3979bd")
    _small_label(ax, 3.96, 2.30, "残差 / NIS", color="#3979bd")
    _arrow(ax, _pt(observations, "bottom"), _pt(quality, "top"), color="#3a8f66")
    _arrow(ax, _pt(quality, "right"), _pt(filtering, "left"), color="#c47a19")
    _small_label(ax, 7.95, 2.30, "有效 / 降权量测", color="#a56512")
    _arrow(ax, _pt(probability, "bottom", 0.70), _pt(filtering, "bottom", 0.20), color="#3979bd", connection="arc3,rad=-0.25")
    _arrow(ax, _pt(filtering, "right"), _pt(posterior, "left"), color="#3979bd")

    # Information exchanged with the CANN state.
    _arrow(ax, _pt(probability, "top", 0.38), (2.62, 4.10), color="#8557b5")
    _small_label(ax, 2.35, 3.28, "运动增量\nΔφ，Δr_R，Δr_T", color="#8557b5", size=10.0)
    _arrow(ax, (7.00, 4.10), _pt(quality, "top", 0.80), color="#8557b5", dashed=True)
    _small_label(ax, 7.52, 3.62, "解码连续性辅助", color="#8557b5", size=10.0)
    _arrow(ax, _pt(posterior, "top", 0.52), (13.53, 4.10), color="#8557b5")
    _small_label(ax, 13.97, 3.25, "可信后验软锚定", color="#8557b5", size=10.2)

    # Probability posterior becomes the next-cycle probability state.
    _arrow(ax, _pt(posterior, "bottom"), _pt(probability, "bottom"), color="#3979bd", dashed=True, connection="arc3,rad=-0.30")
    _small_label(ax, 8.02, 0.98, "进入下一估计周期", color="#3979bd", size=10.4)

    note = _round_box(
        ax, 2.48, 0.18, 11.04, 0.54,
        "类脑解码仅用于连续性与质量辅助，不作为独立物理量测进入概率滤波",
        "#f8fafc", "#cbd5e1", size=11.2, bold=True, zorder=4,
    )

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
