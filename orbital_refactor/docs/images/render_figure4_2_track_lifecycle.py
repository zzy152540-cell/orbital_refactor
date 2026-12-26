from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


OUTPUT_STEM = Path(__file__).resolve().parent / "图4-2_多目标航迹生命周期状态转换"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(
        fname=FONT_BOLD if bold else FONT_REGULAR,
        size=size,
    )


def _state(ax, x, y, w, h, title, detail, fill, line):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fill, edgecolor=line, linewidth=1.8, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h * 0.66, title,
        ha="center", va="center", color="#172033",
        fontproperties=_font(17, bold=True), zorder=4,
    )
    ax.text(
        x + w / 2, y + h * 0.29, detail,
        ha="center", va="center", color="#475569",
        fontproperties=_font(11.5), zorder=4,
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
    connection="arc3,rad=0.0", width=1.7, zorder=2,
):
    arrow = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=15,
        linewidth=width, linestyle="--" if dashed else "-",
        color=color, connectionstyle=connection,
        shrinkA=2, shrinkB=2, zorder=zorder,
    )
    ax.add_patch(arrow)


def _label(ax, x, y, text, *, color="#334155", size=10.8, fill="white"):
    ax.text(
        x, y, text, ha="center", va="center", color=color,
        fontproperties=_font(size, bold=True), zorder=6,
        bbox={
            "boxstyle": "round,pad=0.18", "facecolor": fill,
            "edgecolor": "none", "alpha": 0.96,
        },
    )


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(15.5, 8.1), facecolor="white")
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 8.1)
    ax.axis("off")

    candidate = _state(ax, 1.45, 5.65, 2.75, 1.35, "候选", "累积观测并执行确认", "#f1f5f9", "#64748b")
    tracking = _state(ax, 6.05, 5.65, 2.75, 1.35, "跟踪", "双状态预测与融合更新", "#eaf3ff", "#3979bd")
    coasting = _state(ax, 10.65, 5.65, 2.75, 1.35, "滑行", "仅预测并增大不确定性", "#fff4df", "#c47a19")

    exit_state = _state(ax, 1.45, 2.05, 2.75, 1.35, "退出", "停止更新并归档航迹", "#f1f5f9", "#64748b")
    reacquire = _state(ax, 6.05, 2.05, 2.75, 1.35, "重捕获", "重新关联并连续确认", "#eaf8f0", "#3a8f66")
    lost = _state(ax, 10.65, 2.05, 2.75, 1.35, "丢失", "扩大搜索并等待观测", "#fff0f0", "#b84a4a")

    start = Circle((0.48, 6.325), 0.13, facecolor="#334155", edgecolor="#334155", zorder=4)
    ax.add_patch(start)
    _arrow(ax, (0.63, 6.325), _pt(candidate, "left"))
    _label(ax, 0.95, 6.67, "初始定轨\n形成可行初值", size=9.8)

    # Normal lifecycle and outage path.
    _arrow(ax, _pt(candidate, "right"), _pt(tracking, "left"), color="#3979bd")
    _label(ax, 5.12, 6.66, "连续命中并通过确认", color="#3979bd")

    _arrow(ax, _pt(tracking, "right"), _pt(coasting, "left"), color="#c47a19")
    _label(ax, 9.73, 6.66, "短时缺测 / 遮挡 / 质量异常", color="#a56512")

    _arrow(ax, _pt(coasting, "bottom"), _pt(lost, "top"), color="#b84a4a")
    _label(ax, 12.03, 4.52, "缺测时间或协方差超限", color="#a33e3e")

    # Recovery paths.
    _arrow(
        ax, _pt(coasting, "top", 0.30), _pt(tracking, "top", 0.70),
        color="#3a8f66", connection="arc3,rad=0.28",
    )
    _label(ax, 9.73, 7.57, "有效观测恢复", color="#2f7a56")

    _arrow(ax, _pt(lost, "left", 0.68), _pt(reacquire, "right", 0.68), color="#3a8f66")
    _label(ax, 9.73, 3.24, "重新关联且满足一致性", color="#2f7a56")

    _arrow(ax, _pt(reacquire, "top"), _pt(tracking, "bottom"), color="#3a8f66")
    _label(ax, 7.43, 4.52, "连续确认通过", color="#2f7a56")

    _arrow(
        ax, _pt(reacquire, "right", 0.27), _pt(lost, "left", 0.27),
        color="#b84a4a", dashed=True,
    )
    _label(ax, 9.73, 2.25, "确认失败", color="#a33e3e", size=10.2, fill="#fffafa")

    # Termination paths.
    _arrow(ax, _pt(candidate, "bottom"), _pt(exit_state, "top"), color="#64748b", dashed=True)
    _label(ax, 2.83, 4.52, "确认失败或约束不满足", color="#526174")

    ax.plot(
        [12.03, 12.03, 4.20], [2.05, 1.18, 1.18],
        color="#64748b", linewidth=1.65, linestyle="--", zorder=1,
    )
    _arrow(ax, (4.20, 1.18), _pt(exit_state, "bottom", 0.70), color="#64748b", dashed=True)
    _label(ax, 8.14, 1.18, "超过最大保持时间", color="#526174")

    note = FancyBboxPatch(
        (4.72, 0.20), 8.95, 0.62,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0, zorder=3,
    )
    ax.add_patch(note)
    ax.text(
        9.20, 0.51,
        "滑行和丢失阶段不构造虚假观测；轨道状态失去物理合理性时直接退出",
        ha="center", va="center", color="#475569",
        fontproperties=_font(11.2, bold=True), zorder=4,
    )

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
