from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT_STEM = Path(__file__).resolve().parent / "图4-1_单星双状态多模态融合总体流程"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


PALETTE = {
    "prob": ("#eaf3ff", "#3979bd"),
    "cann": ("#f4ecff", "#8557b5"),
    "obs": ("#eaf8f0", "#3a8f66"),
    "fusion": ("#fff4df", "#c47a19"),
    "neutral": ("#f5f7fa", "#64748b"),
}


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(
        fname=FONT_BOLD if bold else FONT_REGULAR,
        size=size,
    )


def _box(ax, x, y, w, h, text, kind, *, size=14, bold=False, radius=0.12):
    fill, edge = PALETTE[kind]
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.035,rounding_size={radius}",
        linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color="#172033",
        fontproperties=_font(size, bold=bold), linespacing=1.3, zorder=3,
    )
    return {"x": x, "y": y, "w": w, "h": h}


def _pt(box, side):
    if side == "top":
        return box["x"] + box["w"] / 2, box["y"] + box["h"]
    if side == "bottom":
        return box["x"] + box["w"] / 2, box["y"]
    if side == "left":
        return box["x"], box["y"] + box["h"] / 2
    if side == "right":
        return box["x"] + box["w"], box["y"] + box["h"] / 2
    raise ValueError(side)


def _arrow(
    ax, start, end, *, color="#334155", width=1.55,
    style="-", connection="arc3,rad=0.0", zorder=1,
):
    arrow = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=14,
        linewidth=width, linestyle=style, color=color,
        connectionstyle=connection, shrinkA=2, shrinkB=2, zorder=zorder,
    )
    ax.add_patch(arrow)


def _outer_feedback(ax, points, *, color):
    xs, ys = zip(*points)
    ax.plot(
        xs[:-1], ys[:-1], color=color, linewidth=1.45,
        linestyle="--", zorder=0, clip_on=False,
    )
    _arrow(
        ax, points[-2], points[-1], color=color, width=1.45,
        style="--", zorder=0,
    )


def render():
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 10.4), facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.12, 11)
    ax.axis("off")

    previous = _box(
        ax, 3.25, 9.55, 9.5, 1.30,
        "",
        "neutral", size=16, bold=True,
    )
    ax.text(
        8.0, 10.54, "已确认航迹的上一时刻状态",
        ha="center", va="center", color="#172033",
        fontproperties=_font(15, bold=True), zorder=3,
    )
    previous_prob = _box(ax, 3.62, 9.72, 2.62, 0.48, "概率状态", "prob", size=12.5, bold=True, radius=0.08)
    previous_cann = _box(ax, 6.69, 9.72, 2.62, 0.48, "类脑导航状态", "cann", size=12.5, bold=True, radius=0.08)
    previous_track = _box(ax, 9.76, 9.72, 2.62, 0.48, "航迹信息", "neutral", size=12.5, bold=True, radius=0.08)

    dynamics = _box(ax, 0.75, 8.00, 3.65, 0.95, "轨道动力学预测", "prob", size=15, bold=True)
    path_integration = _box(
        ax, 6.18, 8.00, 3.65, 0.95,
        "运动增量驱动的\nCANN路径积分", "cann", size=14, bold=True,
    )
    observations = _box(
        ax, 11.58, 8.00, 3.65, 0.95,
        "雷达 / 红外 / 光学\n标准量测", "obs", size=14, bold=True,
    )

    predicted_prob = _box(
        ax, 0.75, 6.38, 3.65, 0.95,
        "概率预测状态\n及协方差", "prob", size=14, bold=True,
    )
    predicted_cann = _box(
        ax, 6.18, 6.38, 3.65, 0.95,
        "类脑预测活动\n及连续性表征", "cann", size=14, bold=True,
    )
    frontend_check = _box(
        ax, 11.58, 6.38, 3.65, 0.95,
        "前端质量与\n时效性检查", "obs", size=14, bold=True,
    )

    evaluation = _box(
        ax, 4.72, 4.67, 6.56, 1.02,
        "统计残差 / NIS  +  类脑连续性\n多模态观测质量评价",
        "fusion", size=14.5, bold=True,
    )
    update = _box(
        ax, 4.72, 3.06, 6.56, 0.95,
        "单模态滤波 / 联合更新 / 多模态融合",
        "fusion", size=14.5, bold=True,
    )
    posterior = _box(
        ax, 5.63, 1.54, 4.74, 0.90,
        "融合概率后验",
        "prob", size=15.5, bold=True,
    )

    report = _box(
        ax, 0.52, 0.12, 4.45, 0.94,
        "状态 / 协方差 / 派生加速度\n航迹更新与节点报告",
        "neutral", size=13.5, bold=True,
    )
    next_prob = _box(
        ax, 5.78, 0.12, 4.45, 0.94,
        "下一时刻概率状态",
        "prob", size=14, bold=True,
    )
    next_cann = _box(
        ax, 11.03, 0.12, 4.45, 0.94,
        "可信后验软锚定\n下一时刻类脑状态",
        "cann", size=13.5, bold=True,
    )

    # Main forward paths.
    _arrow(ax, _pt(previous_prob, "bottom"), _pt(dynamics, "top"), connection="arc3,rad=0.13")
    _arrow(ax, _pt(previous_cann, "bottom"), _pt(path_integration, "top"))
    _arrow(ax, _pt(dynamics, "bottom"), _pt(predicted_prob, "top"))
    _arrow(ax, _pt(dynamics, "right"), _pt(path_integration, "left"), color="#6b7280", style="--", connection="arc3,rad=-0.18")
    _arrow(ax, _pt(path_integration, "bottom"), _pt(predicted_cann, "top"))
    _arrow(ax, _pt(observations, "bottom"), _pt(frontend_check, "top"))

    # Three information sources enter observation evaluation.
    _arrow(ax, _pt(predicted_prob, "bottom"), (6.00, 5.69), connection="arc3,rad=-0.10")
    _arrow(ax, _pt(predicted_cann, "bottom"), (8.00, 5.69))
    _arrow(ax, _pt(frontend_check, "bottom"), (10.00, 5.69), connection="arc3,rad=0.10")
    _arrow(ax, _pt(evaluation, "bottom"), _pt(update, "top"))
    _arrow(ax, _pt(predicted_prob, "right"), _pt(update, "left"), color="#3979bd", connection="arc3,rad=0.24")
    _arrow(ax, _pt(update, "bottom"), _pt(posterior, "top"))

    # Outputs and state feedback.
    _arrow(ax, _pt(posterior, "left"), _pt(report, "top"), connection="arc3,rad=0.18")
    _arrow(ax, _pt(posterior, "bottom"), _pt(next_prob, "top"))
    _arrow(ax, _pt(posterior, "right"), _pt(next_cann, "top"), color="#8557b5", connection="arc3,rad=-0.18")
    _outer_feedback(
        ax,
        [_pt(next_prob, "bottom"), (8.0, -0.07), (0.18, -0.07),
         (0.18, 10.20), (3.25, 10.20)],
        color="#3979bd",
    )
    _outer_feedback(
        ax,
        [_pt(next_cann, "bottom"), (13.25, -0.07), (15.82, -0.07),
         (15.82, 10.20), (12.75, 10.20)],
        color="#8557b5",
    )

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
