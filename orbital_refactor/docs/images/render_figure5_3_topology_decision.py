from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


OUTPUT_STEM = Path(__file__).resolve().parent / "图5-3_基于GNN_PPO的星群智能拓扑决策流程图"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold=False):
    return font_manager.FontProperties(fname=FONT_BOLD if bold else FONT_REGULAR, size=size)


def _box(ax, x, y, w, h, text, fill, edge, *, size=11.0, lw=1.7, z=4):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.04,rounding_size=0.12",
                       facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color="#172033", fontproperties=_font(size, bold=True),
            linespacing=1.28, zorder=z + 1)
    return (x, y, w, h)


def _diamond(ax, cx, cy, w, h, text, fill="#f8fafc", edge="#64748b", size=10.5):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy),
           (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge,
                         linewidth=1.8, zorder=4))
    ax.text(cx, cy, text, ha="center", va="center", color="#172033",
            fontproperties=_font(size, bold=True), linespacing=1.25, zorder=5)


def _arrow(ax, start, end, *, color="#475569", dashed=False, rad=0.0, lw=1.8, z=2):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=15,
        color=color, linewidth=lw, linestyle=(0, (5, 4)) if dashed else "-",
        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=z,
    ))


def _label(ax, x, y, text, color="#475569", size=9.2):
    ax.text(x, y, text, ha="center", va="center", color=color,
            fontproperties=_font(size, bold=True), zorder=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.4})


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Decision inputs.
    _box(ax, 0.55, 7.72, 4.42, 0.82,
         "节点估计与感知特征\n状态/协方差、模态质量、信息年龄与健康状态",
         "#eaf3ff", "#3979bd", size=10.2)
    _box(ax, 5.79, 7.72, 4.42, 0.82,
         "链路与通信特征\n可见性、时延、丢包、带宽与信息收益",
         "#eaf8f0", "#3a8f66", size=10.2)
    _box(ax, 11.03, 7.72, 4.42, 0.82,
         "拓扑与任务约束\n当前拓扑、资源预算、驻留时间和切换限制",
         "#fff4df", "#c47a19", size=10.2)

    candidate = _box(ax, 4.05, 6.40, 7.90, 0.76,
                     "候选协同图与合法动作集合\n剔除不可见、失联、过期和超出资源约束的节点与链路",
                     "#f1f5f9", "#64748b", size=10.6)

    baseline = _box(ax, 0.75, 4.77, 4.30, 1.05,
                    "确定性拓扑策略（工程基线）\n优先保留有效旧边，按信息收益、通信质量和切换代价选择合法链路",
                    "#eaf3ff", "#3979bd", size=10.0)
    gnn = _box(ax, 6.00, 5.02, 3.15, 0.80,
               "GNN图结构表征（可选）\n聚合节点、链路与全局拓扑特征",
               "#f4ecff", "#8557b5", size=9.8)
    ppo = _box(ax, 10.03, 5.02, 3.15, 0.80,
               "PPO策略动作（可选）\n保持 / 增加 / 移除 / 交换链路",
               "#f4ecff", "#8557b5", size=9.8)

    _diamond(ax, 8.30, 3.92, 4.75, 1.18,
             "合法性掩码与安全检查\n可见性·连接性·带宽·切换预算\n驻留时间·NIS风险·重同步预算",
             fill="#fffdf8", edge="#c47a19", size=9.5)

    learned = _box(ax, 10.95, 2.72, 3.70, 0.72,
                   "执行通过检查的学习型动作",
                   "#f4ecff", "#8557b5", size=10.4)
    fallback = _box(ax, 1.05, 2.72, 4.25, 0.72,
                    "未启用 / 低置信度 / 动作非法\n采用确定性策略安全回退",
                    "#eaf3ff", "#3979bd", size=10.0)
    topology = _box(ax, 5.45, 2.00, 5.10, 0.78,
                    "协同拓扑与通信资源配置\n确定协同邻居、消息优先级和资源分配",
                    "#eaf8f0", "#3a8f66", size=10.6)
    estimator = _box(ax, 4.55, 0.93, 6.90, 0.68,
                     "确定性协同估计\n按合法信息路径执行Schmidt、精确协方差传输或CI",
                     "#eaf3ff", "#3979bd", size=10.4)
    diagnostics = _box(ax, 0.55, 0.18, 4.10, 0.50,
                       "估计质量与资源代价诊断",
                       "#f8fafc", "#94a3b8", size=10.2)
    _box(ax, 5.10, 0.18, 10.30, 0.50,
         "边界：GNN/PPO只配置拓扑与通信资源，不直接修改目标状态、协方差和滤波增益",
         "#f8fafc", "#cbd5e1", size=10.0, lw=1.3)

    # Inputs to candidate graph.
    _arrow(ax, (2.76, 7.72), (6.50, 7.16), color="#64748b")
    _arrow(ax, (8.00, 7.72), (8.00, 7.16), color="#64748b")
    _arrow(ax, (13.24, 7.72), (9.50, 7.16), color="#64748b")

    # Parallel deterministic and learning proposals.
    _arrow(ax, (6.00, 6.40), (2.90, 5.82), color="#3979bd", rad=0.03)
    _arrow(ax, (9.20, 6.40), (7.58, 5.82), color="#8557b5")
    _arrow(ax, (9.15, 5.42), (10.03, 5.42), color="#8557b5")
    _arrow(ax, (2.90, 4.77), (6.35, 4.12), color="#3979bd", rad=-0.08)
    _arrow(ax, (11.60, 5.02), (9.40, 4.30), color="#8557b5", rad=0.05)
    _label(ax, 4.42, 5.95, "基线候选动作", "#285f99", 8.9)
    _label(ax, 9.60, 5.70, "学习型候选动作", "#6f4799", 8.9)

    # Safety selection and fallback.
    _arrow(ax, (9.65, 3.50), (12.80, 3.44), color="#8557b5", rad=-0.08)
    _label(ax, 11.15, 3.60, "学习动作通过", "#6f4799", 8.9)
    _arrow(ax, (6.95, 3.50), (3.15, 3.44), color="#3979bd", rad=0.08)
    _label(ax, 4.90, 3.60, "回退或采用基线", "#285f99", 8.9)
    _arrow(ax, (3.18, 2.72), (6.75, 2.78), color="#3979bd", rad=-0.05)
    _arrow(ax, (12.80, 2.72), (9.25, 2.78), color="#8557b5", rad=0.05)
    _arrow(ax, (8.00, 2.00), (8.00, 1.61), color="#3a8f66")
    _arrow(ax, (4.55, 1.22), (3.20, 0.68), color="#64748b", rad=0.06)

    # Closed diagnostic feedback to the next decision cycle.
    _arrow(ax, (2.60, 0.68), (4.05, 6.72), color="#64748b", dashed=True,
           rad=-0.34, lw=1.5, z=1)
    _label(ax, 1.78, 3.90, "下一决策周期反馈", "#526174", 8.8)

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
