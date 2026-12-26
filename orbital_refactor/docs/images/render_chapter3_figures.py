from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from render_chapter2_figures import ROOT, _arrow, _box, _font, _save


IMAGE_DIR = Path(__file__).resolve().parent


def _group(ax, x, y, width, height, title, *, face, title_size=17):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor=face, edgecolor="#94a3b8", linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2, y + height - 0.055, title,
        ha="center", va="center", color="#1e3a5f",
        fontproperties=_font(title_size, bold=True), linespacing=1.15,
    )
    return patch


def render_overall_modeling_process():
    fig, ax = plt.subplots(figsize=(16, 6.5), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.955, "场景、动力学与三模态观测总体建模过程",
        ha="center", va="center", color="#172033",
        fontproperties=_font(25, bold=True),
    )

    group_y, group_h = 0.10, 0.76
    groups = [
        (0.025, 0.285, "状态与场景基础", "#f4f8fc", "#eaf2fb"),
        (0.355, 0.255, "观测条件建立", "#f4faf6", "#eaf7ef"),
        (0.655, 0.320, "三模态观测形成", "#faf6fd", "#f4eefb"),
    ]
    for x, width, title, group_face, _ in groups:
        _group(ax, x, group_y, width, group_h, title, face=group_face)

    left_x, left_w = 0.055, 0.225
    left_h = 0.12
    left_ys = [0.61, 0.395, 0.18]
    left_labels = [
        "状态、坐标系\n与时间基准定义",
        "轨道动力学建模\n与状态传播",
        "星群任务场景构建",
    ]
    for y, label in zip(left_ys, left_labels):
        _box(ax, left_x, y, left_w, left_h, label,
             face="#eaf2fb", fontsize=16.2)
    _arrow(ax, (left_x + left_w / 2, left_ys[0]),
           (left_x + left_w / 2, left_ys[1] + left_h))
    _arrow(ax, (left_x + left_w / 2, left_ys[1]),
           (left_x + left_w / 2, left_ys[2] + left_h))

    middle_x, middle_w = 0.382, 0.201
    middle_h = 0.13
    _box(ax, middle_x, 0.52, middle_w, middle_h, "星间相对几何计算",
         face="#eaf7ef", fontsize=16.2)
    _box(
        ax, middle_x, 0.265, middle_w, middle_h,
        "遮挡、作用距离\n视场与姿态判断",
        face="#eaf7ef", fontsize=15.8,
    )
    _arrow(ax, (middle_x + middle_w / 2, 0.52),
           (middle_x + middle_w / 2, 0.265 + middle_h))

    right_x, right_w = 0.685, 0.260
    right_h = 0.105
    right_ys = [0.655, 0.49, 0.325, 0.16]
    right_labels = [
        "雷达、红外和光学原始观测生成",
        "目标检测与量测提取",
        "时间对齐、空间转换与质量检查",
        "标准观测形成",
    ]
    for y, label in zip(right_ys, right_labels):
        _box(ax, right_x, y, right_w, right_h, label,
             face="#f4eefb", fontsize=15.5)
    for first_y, second_y in zip(right_ys, right_ys[1:]):
        _arrow(ax, (right_x + right_w / 2, first_y),
               (right_x + right_w / 2, second_y + right_h))

    _arrow(ax, (groups[0][0] + groups[0][1], 0.48),
           (groups[1][0], 0.48), mutation_scale=16)
    _arrow(ax, (groups[1][0] + groups[1][1], 0.48),
           (groups[2][0], 0.48), mutation_scale=16)

    _save(fig, ROOT / "场景动力学与三模态观测总体建模过程")


def render_observation_formation_process():
    fig, ax = plt.subplots(figsize=(16, 7.2), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.965, "多模态原始观测仿真与滤波量测形成过程",
        ha="center", va="center", color="#172033",
        fontproperties=_font(25, bold=True),
    )

    top_y, card_w, card_h = 0.58, 0.205, 0.29
    top_xs = [0.025, 0.268, 0.511, 0.754]
    top_cards = [
        ("卫星物理模型构建", "部件几何", "材料、辐射\n与散射属性", "#f4f8fc", "#eaf2fb"),
        ("状态与相对几何解算", "轨道状态与姿态", "星间相对几何", "#f4f8fc", "#eaf2fb"),
        ("三模态传感器响应计算", "光学反射与红外辐射", "雷达散射", "#f4faf6", "#eaf7ef"),
        ("原始观测生成", "光学/红外焦平面图像", "雷达距离—多普勒数据", "#f4faf6", "#eaf7ef"),
    ]

    bottom_y = 0.12
    bottom_xs = [0.145, 0.3975, 0.65]
    bottom_cards = [
        ("背景与传感器误差叠加", "背景及随机噪声", "系统、标定\n与成像误差", "#fff9ee", "#fff3df"),
        ("目标检测与精确定位", "响应区域检测", "亚像素/亚单元\n精确定位", "#fff9ee", "#fff3df"),
        ("标准观测形成", "量测值与协方差", "质量、时效\n及有效性信息", "#faf6fd", "#f4eefb"),
    ]

    def draw_card(x, y, spec):
        title, item1, item2, group_face, item_face = spec
        _group(ax, x, y, card_w, card_h, title, face=group_face, title_size=15.2)
        item_x = x + 0.014
        item_w = card_w - 0.028
        _box(ax, item_x, y + 0.132, item_w, 0.075, item1,
             face=item_face, fontsize=14.1, radius=0.018)
        _box(ax, item_x, y + 0.035, item_w, 0.075, item2,
             face=item_face, fontsize=13.8, radius=0.018)

    for x, spec in zip(top_xs, top_cards):
        draw_card(x, top_y, spec)
    for x, spec in zip(bottom_xs, bottom_cards):
        draw_card(x, bottom_y, spec)

    for index in range(3):
        _arrow(
            ax, (top_xs[index] + card_w, top_y + card_h / 2),
            (top_xs[index + 1], top_y + card_h / 2), mutation_scale=15,
        )

    # Turn from the fourth top card to the first lower card without crossing
    # any card content.
    turn_x = top_xs[-1] + card_w / 2
    lower_entry_x = bottom_xs[0] + card_w / 2
    route_y = 0.525
    ax.plot(
        [turn_x, turn_x, lower_entry_x],
        [top_y, route_y, route_y], color="#334155", linewidth=1.8,
    )
    _arrow(ax, (lower_entry_x, route_y),
           (lower_entry_x, bottom_y + card_h), mutation_scale=15)

    for index in range(2):
        _arrow(
            ax, (bottom_xs[index] + card_w, bottom_y + card_h / 2),
            (bottom_xs[index + 1], bottom_y + card_h / 2), mutation_scale=15,
        )

    _save(fig, IMAGE_DIR / "图3-2_多模态原始观测与量测形成流程")


if __name__ == "__main__":
    render_overall_modeling_process()
    render_observation_formation_process()
