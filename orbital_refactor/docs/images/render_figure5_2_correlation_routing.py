from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


OUTPUT_STEM = Path(__file__).resolve().parent / "图5-2_多星协同状态更新与相关性处理流程图"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(fname=FONT_BOLD if bold else FONT_REGULAR, size=size)


def _box(ax, x, y, w, h, text, fill, edge, *, size=11.5, bold=True, lw=1.7, z=4):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color="#172033", fontproperties=_font(size, bold=bold),
            linespacing=1.28, zorder=z + 1)
    return (x, y, w, h)


def _diamond(ax, cx, cy, w, h, text, fill="#f8fafc", edge="#64748b", size=11.2):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    p = Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, linewidth=1.8, zorder=4)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", color="#172033",
            fontproperties=_font(size, bold=True), linespacing=1.25, zorder=5)
    return (cx, cy, w, h)


def _arrow(ax, start, end, *, color="#475569", dashed=False, rad=0.0, lw=1.8, z=2):
    p = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=15, color=color,
        linewidth=lw, linestyle=(0, (5, 4)) if dashed else "-",
        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=z,
    )
    ax.add_patch(p)


def _label(ax, x, y, text, color="#475569", size=9.4):
    ax.text(x, y, text, ha="center", va="center", color=color,
            fontproperties=_font(size, bold=True), zorder=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.4})


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Inputs keep the two cooperative information paths explicit.
    b_local = _box(ax, 0.65, 7.70, 4.20, 0.78,
                   "本节点局部状态与协方差\nx_i，P_i，目标/航迹标识",
                   "#eaf3ff", "#3979bd", size=10.8)
    b_report = _box(ax, 5.90, 7.70, 4.20, 0.78,
                    "邻星同目标状态报告\nx_j，P_j，来源与谱系",
                    "#eaf8f0", "#3a8f66", size=10.8)
    b_relative = _box(ax, 11.15, 7.70, 4.20, 0.78,
                      "星间相对观测\nz_ij，R_ij，观测来源",
                      "#fff4df", "#c47a19", size=10.8)

    validate = _box(ax, 4.65, 6.45, 6.70, 0.72,
                    "消息有效性校验与时间对齐\n检查目标身份、参考时刻、序列/版本、重复来源和消息年龄",
                    "#f1f5f9", "#64748b", size=10.6)
    decision = _diamond(ax, 8.0, 5.25, 5.30, 1.15,
                        "信息语义、来源谱系\n与相关性条件判断", size=11.2)

    schmidt = _box(ax, 0.45, 3.16, 3.55, 1.34,
                   "Schmidt / 联合状态更新\n星间相对观测\n联合协方差与交叉相关已维护",
                   "#eaf3ff", "#3979bd", size=10.4)
    exact = _box(ax, 4.25, 3.16, 3.55, 1.34,
                 "精确协方差传输\n共同参考与误差传播可追溯\n恢复P_cc、P_ac后接续协同更新",
                 "#eaf8f0", "#3a8f66", size=10.1)
    ci = _box(ax, 8.05, 3.16, 3.55, 1.34,
              "CI一致性融合\n同一物理目标的多份估计\n交叉相关未知或难以可靠维护",
              "#fff4df", "#c47a19", size=10.2)
    reject = _box(ax, 11.85, 3.16, 3.70, 1.34,
                  "拒绝融合 / 保守回退\n身份或谱系冲突、重复、过期\n必要时忽略、重新同步或诊断",
                  "#fff0f0", "#b64a4a", size=10.0)

    success = _box(ax, 2.25, 1.38, 8.10, 0.92,
                   "协同状态更新结果\n状态、协方差、参考时刻、更新方式及已使用信息来源保持一致记录",
                   "#eaf3ff", "#3979bd", size=11.0)
    fallback = _box(ax, 11.35, 1.38, 4.05, 0.92,
                    "异常与同步处理结果\n记录拒绝原因、回退方式和重同步状态",
                    "#f8fafc", "#94a3b8", size=10.2)

    # Input convergence.
    for x in (2.75, 8.00, 13.25):
        _arrow(ax, (x, 7.70), (8.0, 7.17), color="#64748b", rad=0.0)
    _arrow(ax, (8.0, 6.45), (8.0, 5.83), color="#64748b")

    # Routing by semantics and correlation knowledge.
    _arrow(ax, (6.35, 4.80), (2.22, 4.50), color="#3979bd", rad=0.08)
    _arrow(ax, (7.45, 4.68), (6.02, 4.50), color="#3a8f66", rad=0.04)
    _arrow(ax, (8.55, 4.68), (9.82, 4.50), color="#c47a19", rad=-0.04)
    _arrow(ax, (9.65, 4.80), (13.70, 4.50), color="#b64a4a", rad=-0.08)
    _label(ax, 3.78, 4.92, "相对观测且相关性已维护", "#285f99", 9.0)
    _label(ax, 6.30, 4.62, "共同参考可追溯", "#2e7455", 9.0)
    _label(ax, 9.72, 4.62, "同目标、相关性未知", "#985c12", 9.0)
    _label(ax, 12.48, 4.92, "语义或谱系不一致", "#9a3f3f", 9.0)

    # Successful methods and fallback results.
    _arrow(ax, (2.22, 3.16), (4.50, 2.30), color="#3979bd", rad=-0.06)
    _arrow(ax, (6.02, 3.16), (6.15, 2.30), color="#3a8f66")
    _arrow(ax, (9.82, 3.16), (8.15, 2.30), color="#c47a19", rad=0.06)
    _arrow(ax, (13.70, 3.16), (13.38, 2.30), color="#b64a4a")

    # Exact transport restores correlation data and can support subsequent relative-observation update.
    _arrow(ax, (4.25, 3.86), (4.00, 3.86), color="#3a8f66", dashed=True, rad=0.0, lw=1.5)
    _label(ax, 4.10, 2.78, "恢复相关性后可接续Schmidt更新", "#2e7455", 8.8)

    _box(ax, 2.65, 0.35, 10.70, 0.48,
         "基本原则：先校验语义、时间和信息来源，再选择相关性一致的协同方法；已使用信息不得经转发重复进入后验",
         "#f8fafc", "#cbd5e1", size=10.0, lw=1.3)

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
