from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT_STEM = Path(__file__).resolve().parent / "图4-4_单星多模态滤波与融合结构"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(
        fname=FONT_BOLD if bold else FONT_REGULAR,
        size=size,
    )


def _box(ax, x, y, w, h, text, fill, edge, *, size=13, bold=True, zorder=3):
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


def _label(ax, x, y, text, *, color="#475569", size=10.2):
    ax.text(
        x, y, text, ha="center", va="center", color=color,
        fontproperties=_font(size, bold=True), zorder=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.5},
    )


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 9.0), facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Shared inputs.
    shared = _box(ax, 0.35, 7.65, 10.95, 1.02, "", "#f8fafc", "#94a3b8", zorder=2)
    ax.text(0.72, 8.49, "共同输入", ha="left", va="center", color="#475569",
            fontproperties=_font(11.5, bold=True), zorder=5)
    prior = _box(ax, 0.72, 7.83, 2.35, 0.60, "共同预测状态  x_pred，P_pred", "#eaf3ff", "#3979bd", size=11.7)
    radar = _box(ax, 3.42, 7.83, 2.15, 0.60, "雷达  rho，rho_dot\nR_rad，q_rad，有效标志", "#eaf8f0", "#3a8f66", size=9.9)
    infrared = _box(ax, 5.78, 7.83, 2.15, 0.60, "红外  Az，El\nR_ir，q_ir，有效标志", "#eaf8f0", "#3a8f66", size=10.2)
    optical = _box(ax, 8.14, 7.83, 2.15, 0.60, "光学  u，v\nR_opt，q_opt，有效标志", "#eaf8f0", "#3a8f66", size=10.2)
    cann_quality = _box(
        ax, 11.55, 7.73, 2.02, 0.82,
        "类脑辅助特征\n稳定度·连续性·锚定年龄",
        "#f4ecff", "#8557b5", size=9.8,
    )
    mode = _box(ax, 13.80, 7.73, 1.83, 0.82, "融合模式配置\n结构择一运行", "#f1f5f9", "#64748b", size=10.5)

    # Two alternative processing structures.
    unified_panel = _box(ax, 0.35, 2.20, 7.25, 4.92, "", "#fbfdff", "#7aa6d3", zorder=1)
    federal_panel = _box(ax, 7.90, 2.20, 7.73, 4.92, "", "#fffdf8", "#d8a15a", zorder=1)
    ax.text(3.98, 6.78, "A  统一滤波模式", ha="center", va="center", color="#285f99",
            fontproperties=_font(16, bold=True), zorder=6)
    ax.text(11.77, 6.78, "B  分模态联邦滤波模式", ha="center", va="center", color="#9a5c12",
            fontproperties=_font(16, bold=True), zorder=6)

    unified_input = _box(ax, 1.48, 5.87, 4.98, 0.55, "共同预测 + 经观测/类脑辅助质量评价的有效量测", "#f1f5f9", "#94a3b8", size=10.4)
    sequential = _box(ax, 0.88, 4.32, 2.90, 1.02, "顺序更新\n按确定次序依次执行EKF", "#eaf3ff", "#3979bd", size=12.2)
    joint = _box(ax, 4.18, 4.32, 2.90, 1.02, "联合更新\n分块堆叠 z、H、R", "#eaf3ff", "#3979bd", size=12.2)
    unified_posterior = _box(ax, 2.18, 2.77, 3.64, 0.90, "统一滤波后验  x_u，P_u", "#eaf3ff", "#3979bd", size=13.6)
    _label(ax, 3.98, 3.98, "更新方式二选一；每条物理观测仅使用一次", color="#526174", size=10.0)

    federal_input = _box(ax, 9.03, 5.87, 5.46, 0.55, "共同预测 + 经观测/类脑辅助质量评价的分模态输入", "#f1f5f9", "#94a3b8", size=10.4)
    radar_branch = _box(ax, 8.27, 4.63, 2.12, 0.94, "雷达局部滤波\nx_rad，P_rad，NIS", "#eaf8f0", "#3a8f66", size=10.8)
    infrared_branch = _box(ax, 10.71, 4.63, 2.12, 0.94, "红外局部滤波\nx_ir，P_ir，NIS", "#eaf8f0", "#3a8f66", size=10.8)
    optical_branch = _box(ax, 13.15, 4.63, 2.12, 0.94, "光学局部滤波\nx_opt，P_opt，NIS", "#eaf8f0", "#3a8f66", size=10.8)
    correlation = _box(ax, 10.35, 3.68, 2.84, 0.60, "分支相关性条件", "#f1f5f9", "#64748b", size=11.4)
    information_fusion = _box(ax, 8.72, 2.63, 2.92, 0.76, "信息融合\n独立性已由信息分配保证", "#fff4df", "#c47a19", size=10.8)
    ci_fusion = _box(ax, 11.92, 2.63, 2.92, 0.76, "CI一致性融合\n局部估计交叉相关未知", "#fff4df", "#c47a19", size=10.8)

    # Shared-input and mode-selection arrows.
    _arrow(ax, (5.90, 7.65), _pt(unified_input, "top"), color="#64748b")
    _arrow(ax, (8.20, 7.65), _pt(federal_input, "top"), color="#64748b")
    _arrow(ax, _pt(cann_quality, "bottom", 0.32), _pt(unified_input, "top", 0.78), color="#8557b5", dashed=True, connection="arc3,rad=-0.18")
    _arrow(ax, _pt(cann_quality, "bottom", 0.68), _pt(federal_input, "top", 0.72), color="#8557b5", dashed=True, connection="arc3,rad=0.10")
    _arrow(ax, _pt(mode, "bottom", 0.35), (5.95, 7.12), color="#64748b", dashed=True, connection="arc3,rad=-0.10")
    _arrow(ax, _pt(mode, "bottom", 0.65), (12.00, 7.12), color="#64748b", dashed=True)

    # Unified-filtering path.
    _arrow(ax, _pt(unified_input, "bottom", 0.30), _pt(sequential, "top"), color="#3979bd")
    _arrow(ax, _pt(unified_input, "bottom", 0.70), _pt(joint, "top"), color="#3979bd")
    _arrow(ax, _pt(sequential, "bottom"), _pt(unified_posterior, "top", 0.32), color="#3979bd")
    _arrow(ax, _pt(joint, "bottom"), _pt(unified_posterior, "top", 0.68), color="#3979bd")

    # Federated-filtering path.
    _arrow(ax, _pt(federal_input, "bottom", 0.18), _pt(radar_branch, "top"), color="#3a8f66")
    _arrow(ax, _pt(federal_input, "bottom", 0.50), _pt(infrared_branch, "top"), color="#3a8f66")
    _arrow(ax, _pt(federal_input, "bottom", 0.82), _pt(optical_branch, "top"), color="#3a8f66")
    _arrow(ax, _pt(radar_branch, "bottom"), _pt(correlation, "top", 0.20), color="#64748b")
    _arrow(ax, _pt(infrared_branch, "bottom"), _pt(correlation, "top", 0.50), color="#64748b")
    _arrow(ax, _pt(optical_branch, "bottom"), _pt(correlation, "top", 0.80), color="#64748b")
    _arrow(ax, _pt(correlation, "bottom", 0.30), _pt(information_fusion, "top"), color="#c47a19")
    _arrow(ax, _pt(correlation, "bottom", 0.70), _pt(ci_fusion, "top"), color="#c47a19")

    # Common output semantics.
    output = _box(ax, 4.55, 0.92, 4.20, 0.82, "统一状态输出  x_f，P_f\n由后验动力学计算派生加速度", "#eaf3ff", "#3979bd", size=12.4)
    anchor = _box(ax, 10.03, 0.92, 3.36, 0.82, "可信后验软锚定\n更新下一周期类脑导航状态", "#f4ecff", "#8557b5", size=11.5)
    _arrow(ax, _pt(unified_posterior, "bottom"), _pt(output, "top", 0.30), color="#3979bd", connection="arc3,rad=0.08")
    _arrow(ax, _pt(information_fusion, "bottom"), _pt(output, "top", 0.64), color="#c47a19", connection="arc3,rad=-0.10")
    _arrow(ax, _pt(ci_fusion, "bottom"), _pt(output, "top", 0.82), color="#c47a19", connection="arc3,rad=-0.12")
    _arrow(ax, _pt(output, "right"), _pt(anchor, "left"), color="#8557b5")

    note = _box(
        ax, 1.28, 0.16, 13.44, 0.46,
        "类脑特征仅辅助质量评价，不作为独立物理量测；两种结构择一运行，CI仅融合对同一目标形成的局部后验",
        "#f8fafc", "#cbd5e1", size=10.8, bold=True, zorder=4,
    )

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
