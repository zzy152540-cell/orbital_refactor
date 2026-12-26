from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float, *, bold: bool = False):
    return font_manager.FontProperties(
        fname=FONT_BOLD if bold else FONT_REGULAR,
        size=size,
    )


def _box(ax, x, y, width, height, text, *, face, edge="#64748b",
         fontsize=20, bold=True, radius=0.035, linewidth=1.5):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2, y + height / 2, text,
        ha="center", va="center", color="#172033",
        fontproperties=_font(fontsize, bold=bold), linespacing=1.28,
    )
    return patch


def _arrow(ax, start, end, *, color="#334155", linewidth=1.8,
           style="-|>", mutation_scale=16, connectionstyle="arc3",
           linestyle="-"):
    arrow = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=mutation_scale,
        linewidth=linewidth, color=color, linestyle=linestyle,
        connectionstyle=connectionstyle, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(arrow)
    return arrow


def _save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(
        stem.with_suffix(".png"), dpi=220,
        bbox_inches="tight", pad_inches=0.08, facecolor="white",
    )
    plt.close(fig)


def render_technical_route():
    fig, ax = plt.subplots(figsize=(16, 6.6), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.965, "卫星状态感知总体技术路线",
        ha="center", va="center", color="#172033",
        fontproperties=_font(25, bold=True),
    )

    top_y, top_h = 0.70, 0.14
    top_specs = [
        (0.014, 0.115, "星群场景\n与轨道初值"),
        (0.147, 0.105, "轨道动力学\n传播"),
        (0.270, 0.105, "可见性与\n姿态判断"),
        (0.393, 0.150, "雷达/红外/光学\n观测建模与量测生成"),
        (0.561, 0.132, "初始定轨、航迹\n建立与观测关联"),
        (0.711, 0.165, "概率状态与类脑\n导航状态预测"),
    ]
    for x, width, label in top_specs:
        _box(
            ax, x, top_y, width, top_h, label,
            face="#e8f1fb" if x < 0.55 else "#eaf7ef",
            fontsize=15.2,
        )
    for current, following in zip(top_specs, top_specs[1:]):
        x, width, _ = current
        next_x, _, _ = following
        _arrow(
            ax, (x + width, top_y + top_h / 2),
            (next_x, top_y + top_h / 2), mutation_scale=15,
        )

    # Lower single-satellite loop and cooperative loop retain the organization
    # of the original route figure, while the compact left chain frees space
    # for larger text.
    g = (0.405, 0.405, 0.205, 0.14)
    anchor = (0.655, 0.405, 0.125, 0.14)
    local = (0.655, 0.215, 0.125, 0.13)
    assess = (0.820, 0.215, 0.155, 0.13)
    topology = (0.405, 0.035, 0.205, 0.13)
    update = (0.655, 0.035, 0.145, 0.13)
    output = (0.835, 0.035, 0.150, 0.13)

    _box(ax, *g, "观测评价、滤波\n与多模态融合", face="#eaf7ef", fontsize=16.3)
    _box(ax, *anchor, "可信后验\n软锚定", face="#f4eefb", fontsize=15.5)
    _box(ax, *local, "节点局部\n状态", face="#eaf7ef", fontsize=15.5)
    _box(ax, *assess, "节点与链路评价", face="#fff3df", fontsize=15.5)
    _box(
        ax, *topology, "确定性策略及可选\nGNN/PPO拓扑决策",
        face="#fff3df", fontsize=15.2,
    )
    _box(ax, *update, "相关性维护\n与协同更新", face="#fff3df", fontsize=15.2)
    _box(
        ax, *output, "状态、协方差\n及诊断信息输出",
        face="#f4eefb", fontsize=15.2,
    )

    prediction = top_specs[-1]
    px, pw, _ = prediction
    _arrow(
        ax, (px + pw * 0.38, top_y),
        (g[0] + g[2] * 0.70, g[1] + g[3]),
        connectionstyle="arc3,rad=0.12", mutation_scale=15,
    )
    _arrow(ax, (g[0] + g[2], g[1] + g[3] / 2),
           (anchor[0], anchor[1] + anchor[3] / 2), mutation_scale=15)
    _arrow(
        ax, (anchor[0] + anchor[2], anchor[1] + anchor[3] * 0.70),
        (px + pw * 0.72, top_y), color="#7c3aed", linewidth=1.8,
        linestyle="--", connectionstyle="arc3,rad=-0.23", mutation_scale=15,
    )
    _arrow(
        ax, (g[0] + g[2] * 0.78, g[1]),
        (local[0], local[1] + local[3] * 0.72),
        connectionstyle="arc3,rad=-0.12", mutation_scale=15,
    )
    _arrow(ax, (local[0] + local[2], local[1] + local[3] / 2),
           (assess[0], assess[1] + assess[3] / 2), mutation_scale=15)
    assess_drop_x = assess[0] + assess[2] * 0.72
    topology_entry_x = topology[0] + topology[2] * 0.52
    routing_y = 0.188
    ax.plot(
        [assess_drop_x, assess_drop_x, topology_entry_x],
        [assess[1], routing_y, routing_y],
        color="#334155", linewidth=1.8,
    )
    _arrow(
        ax, (topology_entry_x, routing_y),
        (topology_entry_x, topology[1] + topology[3]), mutation_scale=15,
    )
    _arrow(ax, (topology[0] + topology[2], topology[1] + topology[3] / 2),
           (update[0], update[1] + update[3] / 2), mutation_scale=15)
    _arrow(ax, (update[0] + update[2], update[1] + update[3] / 2),
           (output[0], output[1] + output[3] / 2), mutation_scale=15)
    _arrow(
        ax, (update[0] + update[2] * 0.80, update[1] + update[3]),
        (assess[0] + assess[2] * 0.60, assess[1]),
        color="#7c3aed", linewidth=1.8, linestyle="--",
        connectionstyle="arc3", mutation_scale=15,
    )

    _save(fig, ROOT / "卫星状态感知总体技术路线图")


def render_software_architecture():
    fig, ax = plt.subplots(figsize=(16, 7.5), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.965, "卫星状态感知软件总体架构与数据流",
        ha="center", va="center", color="#172033",
        fontproperties=_font(25, bold=True),
    )

    input_x, input_y, input_w, input_h = 0.012, 0.43, 0.115, 0.125
    _box(
        ax, input_x, input_y, input_w, input_h, "星群任务\n初始化",
        face="#eef2f7", fontsize=17.5,
    )

    group_xs = [0.155, 0.365, 0.575, 0.785]
    group_w, group_y, group_h = 0.19, 0.12, 0.77
    titles = [
        "场景、动力学\n与观测处理",
        "单星类脑多模态\n状态估计",
        "多星协同状态估计",
        "状态感知结果输出",
    ]
    items = [
        [
            "场景与轨道动力学",
            "三模态原始观测生成\n与标准量测形成",
            "时空同步与质量检查",
        ],
        [
            "目标初始化与航迹管理",
            "概率状态与\n类脑状态预测",
            "观测评价、滤波\n与多模态融合",
        ],
        [
            "节点信息交换与同步",
            "相关性维护\n与协同状态更新",
            "拓扑与资源决策\n节点异常处理",
        ],
        [
            "目标状态、派生加速度\n与协方差",
            "航迹、模态\n与协同状态",
            "记录、统计与可视化",
        ],
    ]
    faces = ["#f4f8fc", "#f4faf6", "#fff9ee", "#faf6fd"]
    box_faces = ["#eaf2fb", "#eaf7ef", "#fff3df", "#f4eefb"]

    box_h = 0.13
    box_ys = [0.64, 0.405, 0.17]
    for gx, title, group_items, group_face, item_face in zip(
        group_xs, titles, items, faces, box_faces,
    ):
        group = FancyBboxPatch(
            (gx, group_y), group_w, group_h,
            boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=group_face, edgecolor="#94a3b8", linewidth=1.5,
        )
        ax.add_patch(group)
        ax.text(
            gx + group_w / 2, 0.845, title,
            ha="center", va="center", color="#1e3a5f",
            fontproperties=_font(15.5, bold=True), linespacing=1.15,
        )
        for by, label in zip(box_ys, group_items):
            _box(
                ax, gx + 0.014, by, group_w - 0.028, box_h, label,
                face=item_face, fontsize=15.5, edge="#94a3b8",
            )
        _arrow(
            ax,
            (gx + group_w / 2, box_ys[0]),
            (gx + group_w / 2, box_ys[1] + box_h),
            mutation_scale=14,
        )
        _arrow(
            ax,
            (gx + group_w / 2, box_ys[1]),
            (gx + group_w / 2, box_ys[2] + box_h),
            mutation_scale=14,
        )

    center_y = 0.49
    _arrow(ax, (input_x + input_w, center_y), (group_xs[0], center_y))
    for index in range(3):
        left = group_xs[index] + group_w
        right = group_xs[index + 1]
        _arrow(ax, (left, center_y), (right, center_y))

    _save(fig, ROOT / "卫星状态感知软件总体架构图")


if __name__ == "__main__":
    render_technical_route()
    render_software_architecture()
