from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle


OUTPUT_STEM = Path(__file__).resolve().parent / "图5-1_多星协同观测与节点信息交互示意图"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(
        fname=FONT_BOLD if bold else FONT_REGULAR,
        size=size,
    )


def _satellite(ax, x, y, label):
    # Solar panels and bus are deliberately schematic and not to scale.
    panel_fill, panel_edge = "#dcecff", "#3979bd"
    ax.add_patch(Rectangle((x - 0.88, y - 0.24), 0.58, 0.48,
                           facecolor=panel_fill, edgecolor=panel_edge,
                           linewidth=1.6, zorder=4))
    ax.add_patch(Rectangle((x + 0.30, y - 0.24), 0.58, 0.48,
                           facecolor=panel_fill, edgecolor=panel_edge,
                           linewidth=1.6, zorder=4))
    for dx in (-0.69, 0.49):
        ax.plot([x + dx, x + dx], [y - 0.24, y + 0.24], color="#8eb7df", lw=0.9, zorder=5)
    ax.add_patch(FancyBboxPatch(
        (x - 0.32, y - 0.36), 0.64, 0.72,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#f8fafc", edgecolor="#334155", linewidth=1.8, zorder=6,
    ))
    ax.add_patch(Circle((x, y + 0.08), 0.09, facecolor="#f2b84b",
                        edgecolor="#9a5c12", linewidth=1.0, zorder=7))
    ax.text(x, y - 0.10, label, ha="center", va="center", color="#172033",
            fontproperties=_font(12.4, bold=True), zorder=8)
    ax.text(x, y - 0.68, "雷达 · 红外 · 光学\n本地目标估计", ha="center", va="center", color="#526174",
            fontproperties=_font(8.7, bold=True), linespacing=1.25, zorder=8,
            bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.96,
                  "boxstyle": "round,pad=0.22"})


def _target(ax, x, y, label):
    ax.add_patch(Circle((x, y), 0.38, facecolor="#fff1df", edgecolor="#c47a19",
                        linewidth=1.8, zorder=5))
    ax.plot([x - 0.26, x + 0.26], [y, y], color="#c47a19", lw=1.5, zorder=6)
    ax.plot([x, x], [y - 0.26, y + 0.26], color="#c47a19", lw=1.5, zorder=6)
    ax.text(x, y - 0.62, f"目标 {label}", ha="center", va="center", color="#8a510f",
            fontproperties=_font(10.0, bold=True), zorder=8)


def _arrow(ax, start, end, color, *, dashed=False, both=False, rad=0.0, width=2.0, zorder=2):
    style = "<|-|>" if both else "-|>"
    patch = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=15,
        linewidth=width, linestyle=(0, (5, 4)) if dashed else "-",
        color=color, connectionstyle=f"arc3,rad={rad}",
        shrinkA=17, shrinkB=17, zorder=zorder,
    )
    ax.add_patch(patch)


def _edge_label(ax, x, y, text, color):
    ax.text(x, y, text, ha="center", va="center", color=color,
            fontproperties=_font(9.4, bold=True), zorder=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.4})


def _box(ax, x, y, w, h, text, fill, edge, size=10.5):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=fill, edgecolor=edge, linewidth=1.5, zorder=5,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="#172033",
            fontproperties=_font(size, bold=True), linespacing=1.35, zorder=6)


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Light orbital context only; it does not imply precise trajectories.
    ax.plot([0.45, 3.0, 6.8, 10.8, 15.45], [2.0, 5.5, 7.7, 6.5, 3.6],
            color="#e2e8f0", lw=1.3, ls=(0, (4, 5)), zorder=0)
    ax.plot([0.8, 3.4, 7.2, 11.8, 15.2], [7.0, 4.0, 2.0, 2.8, 5.7],
            color="#edf2f7", lw=1.2, ls=(0, (4, 5)), zorder=0)

    nodes = {
        "S1": (1.95, 6.65),
        "S2": (5.65, 7.15),
        "S3": (9.25, 6.55),
        "S4": (4.25, 2.85),
    }
    for name, (x, y) in nodes.items():
        _satellite(ax, x, y, name)
    targets = {"T1": (13.10, 5.65), "T2": (11.25, 2.35)}
    _target(ax, *targets["T1"], "T1")
    _target(ax, *targets["T2"], "T2")

    obs = "#d97706"
    comm = "#2563a8"

    # Multiple sensing nodes can observe the same target with any currently valid modality.
    _arrow(ax, nodes["S1"], targets["T1"], obs, rad=-0.13, width=2.05)
    _arrow(ax, nodes["S2"], targets["T1"], obs, rad=-0.06, width=2.05)
    _arrow(ax, nodes["S3"], targets["T1"], obs, rad=0.04, width=2.05)
    _edge_label(ax, 10.90, 6.18, "多星共同观测 T1", obs)
    _arrow(ax, nodes["S2"], targets["T2"], obs, rad=0.10, width=2.05)
    _arrow(ax, nodes["S4"], targets["T2"], obs, rad=-0.05, width=2.05)
    _edge_label(ax, 8.10, 3.34, "多星共同观测 T2", obs)

    # Communication topology among sensing nodes; it is not the same as observation geometry.
    _arrow(ax, nodes["S1"], nodes["S2"], comm, dashed=True, both=True, rad=-0.10, width=2.0)
    _arrow(ax, nodes["S2"], nodes["S3"], comm, dashed=True, both=True, rad=-0.10, width=2.0)
    _arrow(ax, nodes["S1"], nodes["S4"], comm, dashed=True, both=True, rad=0.08, width=2.0)
    _arrow(ax, nodes["S4"], nodes["S3"], comm, dashed=True, both=True, rad=0.15, width=2.0)
    _edge_label(ax, 6.88, 5.38, "交换同目标局部估计", comm)

    # Compact message contract and legend.
    _box(ax, 0.55, 0.35, 5.05, 1.08,
         "各观测节点形成目标局部估计\n目标/航迹标识  ·  x，P  ·  来源与谱系  ·  时间戳  ·  质量与健康状态",
         "#f1f5f9", "#64748b", size=9.8)
    _box(ax, 6.05, 0.35, 4.52, 1.08,
         "同一目标的多份局部估计进入协同层\n完成时间对齐、来源校验和相关性一致处理",
         "#f8fafc", "#94a3b8", size=10.0)

    # Legend uses actual line styles so it remains intelligible in grayscale.
    ax.plot([11.15, 12.15], [1.10, 1.10], color=obs, lw=2.3, zorder=7)
    ax.add_patch(FancyArrowPatch((11.15, 1.10), (12.15, 1.10), arrowstyle="-|>",
                                 mutation_scale=14, color=obs, lw=2.3, zorder=8))
    ax.text(12.35, 1.10, "三模态目标观测边（有方向）", ha="left", va="center", color="#7c4a0c",
            fontproperties=_font(9.8, bold=True), zorder=8)
    ax.add_patch(FancyArrowPatch((11.15, 0.62), (12.15, 0.62), arrowstyle="<|-|>",
                                 mutation_scale=14, color=comm, lw=2.1,
                                 linestyle=(0, (5, 4)), zorder=8))
    ax.text(12.35, 0.62, "状态报告通信边（双向示意）", ha="left", va="center", color="#1f568a",
            fontproperties=_font(9.8, bold=True), zorder=8)

    ax.text(15.35, 8.58, "设计示意，空间关系非按比例", ha="right", va="center",
            color="#64748b", fontproperties=_font(9.6, bold=True))

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
