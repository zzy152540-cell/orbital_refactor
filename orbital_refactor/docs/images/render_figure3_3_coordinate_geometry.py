from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image, ImageChops

from render_chapter2_figures import _font


SOURCE_DIR = Path(r"D:\TexFiles\sysu-thesis-zzy\sysu-thesis-2.0.20260112\image\chap02")
IMAGE_DIR = Path(__file__).resolve().parent
ASSET_DIR = IMAGE_DIR / "_figure3_3_assets"
OUTPUT_STEM = IMAGE_DIR / "图3-3_卫星状态感知坐标系及星间观测几何关系"


def _crop_white(image: Image.Image, padding: int = 12) -> Image.Image:
    rgb = image.convert("RGB")
    background = Image.new("RGB", rgb.size, "white")
    difference = ImageChops.difference(rgb, background).convert("L")
    difference = difference.point(lambda value: 255 if value > 8 else 0)
    bbox = difference.getbbox()
    if bbox is None:
        return rgb
    left, top, right, bottom = bbox
    left = max(0, left - padding)
    top = max(0, top - padding)
    right = min(rgb.width, right + padding)
    bottom = min(rgb.height, bottom + padding)
    return rgb.crop((left, top, right, bottom))


def _panel(ax, x, y, width, height, title, label):
    panel = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor="#fbfdff", edgecolor="#94a3b8", linewidth=1.3,
    )
    ax.add_patch(panel)
    ax.text(
        x + width / 2, y + height - 0.028, f"{label}  {title}",
        ha="center", va="center", color="#1e3a5f",
        fontproperties=_font(13.0, bold=True),
    )
    return panel


def _show_image(ax, image, x, y, width, height, *, pad_x=0.012, pad_top=0.06, pad_bottom=0.012):
    available_width = width - 2 * pad_x
    available_height = height - pad_top - pad_bottom
    ratio = image.width / image.height
    target_ratio = available_width / available_height
    if ratio >= target_ratio:
        draw_width = available_width
        draw_height = draw_width / ratio
    else:
        draw_height = available_height
        draw_width = draw_height * ratio
    left = x + (width - draw_width) / 2
    bottom = y + pad_bottom + (available_height - draw_height) / 2
    ax.imshow(
        image, extent=(left, left + draw_width, bottom, bottom + draw_height),
        origin="upper", zorder=2,
    )


def _arrow(
    ax, start, end, color, label=None, label_offset=(0, 0),
    linewidth=2.0, label_size=10.5,
):
    arrow = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=16,
        linewidth=linewidth, color=color, shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label, ha="center", va="center", color=color,
            fontproperties=_font(label_size, bold=True),
        )


def _draw_sensor_coordinate_panel(ax, x, y, width, height):
    inner_left = x + 0.025
    inner_right = x + width - 0.025
    center_y = y + height * 0.46

    # Coordinate transformation chain.
    chain_y = y + height * 0.76
    chain_labels = ["ECI", "RTN", "本体 b", "传感器 s"]
    chain_widths = [width * 0.14, width * 0.14, width * 0.20, width * 0.22]
    chain_gap = width * 0.035
    chain_x = [inner_left]
    for previous_width in chain_widths[:-1]:
        chain_x.append(chain_x[-1] + previous_width + chain_gap)
    for cx, cw, text in zip(chain_x, chain_widths, chain_labels):
        box = FancyBboxPatch(
            (cx, chain_y), cw, height * 0.11,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            facecolor="#eef5fb", edgecolor="#94a3b8", linewidth=1.1,
        )
        ax.add_patch(box)
        ax.text(
            cx + cw / 2, chain_y + height * 0.055, text,
            ha="center", va="center", color="#172033",
            fontproperties=_font(8.8, bold=True),
        )
    for index in range(3):
        _arrow(
            ax,
            (chain_x[index] + chain_widths[index], chain_y + height * 0.055),
            (chain_x[index + 1], chain_y + height * 0.055),
            "#475569", linewidth=1.4,
        )

    # Simplified satellite body and solar arrays.
    body_x = x + width * 0.38
    body_y = y + height * 0.34
    body_w = width * 0.20
    body_h = height * 0.16
    ax.add_patch(Rectangle(
        (body_x, body_y), body_w, body_h,
        facecolor="#dbe6f1", edgecolor="#334155", linewidth=1.4,
    ))
    ax.add_patch(Rectangle(
        (body_x - width * 0.18, body_y + body_h * 0.18),
        width * 0.16, body_h * 0.64,
        facecolor="#9fc3df", edgecolor="#334155", linewidth=1.1,
    ))
    ax.add_patch(Rectangle(
        (body_x + body_w + width * 0.02, body_y + body_h * 0.18),
        width * 0.16, body_h * 0.64,
        facecolor="#9fc3df", edgecolor="#334155", linewidth=1.1,
    ))
    origin = (body_x + body_w / 2, body_y + body_h / 2)
    _arrow(ax, origin, (origin[0] + width * 0.16, origin[1]), "#2563eb", "$x_b$")
    _arrow(ax, origin, (origin[0], origin[1] + height * 0.18), "#16a34a", "$z_b$")
    _arrow(ax, origin, (origin[0] - width * 0.10, origin[1] - height * 0.12), "#dc2626", "$y_b$")

    # Sensor frame: +x_s is the boresight, y_s-z_s is the focal plane.
    sensor_origin = (body_x + body_w, body_y + body_h * 0.70)
    image_plane_x = sensor_origin[0] + width * 0.20
    plane = Polygon(
        [
            (image_plane_x, sensor_origin[1] - height * 0.13),
            (image_plane_x + width * 0.07, sensor_origin[1] - height * 0.08),
            (image_plane_x + width * 0.07, sensor_origin[1] + height * 0.13),
            (image_plane_x, sensor_origin[1] + height * 0.08),
        ],
        closed=True, facecolor="#dbeafe", edgecolor="#0284c7",
        linewidth=1.2, alpha=0.85,
    )
    ax.add_patch(plane)
    _arrow(
        ax, sensor_origin,
        (inner_right - width * 0.02, sensor_origin[1]),
        "#f59e0b", "$+x_s$（光轴）", (0, height * 0.045),
        linewidth=2.4, label_size=10.5,
    )
    _arrow(
        ax, (image_plane_x + width * 0.035, sensor_origin[1]),
        (image_plane_x + width * 0.035, sensor_origin[1] + height * 0.16),
        "#0284c7", linewidth=1.6,
    )
    _arrow(
        ax, (image_plane_x + width * 0.035, sensor_origin[1]),
        (image_plane_x - width * 0.05, sensor_origin[1] - height * 0.10),
        "#0284c7", linewidth=1.6,
    )
    ax.text(
        image_plane_x + width * 0.01, sensor_origin[1] - height * 0.15,
        "$y_s$—$z_s$像面", ha="center", va="center", color="#0284c7",
        fontproperties=_font(8.8, bold=True),
    )
    ax.text(
        x + width / 2, y + height * 0.12,
        "姿态矩阵与安装矩阵完成\nECI—本体—传感器坐标转换",
        ha="center", va="center", color="#475569",
        fontproperties=_font(9.2, bold=True), linespacing=1.15,
    )


def render():
    images = {
        stem: _crop_white(Image.open(ASSET_DIR / f"{stem}.png"))
        for stem in ("ECI", "RTN", "scenario")
    }

    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.965, "卫星状态感知坐标系及星间观测几何关系",
        ha="center", va="center", color="#172033",
        fontproperties=_font(25, bold=True),
    )

    panels = [
        (0.018, 0.525, 0.245, 0.38, "ECI惯性坐标系", "（a）"),
        (0.275, 0.525, 0.335, 0.38, "RTN局部轨道坐标系", "（b）"),
        (0.622, 0.525, 0.360, 0.38, "本体与传感器坐标转换", "（c）"),
        (0.055, 0.055, 0.890, 0.425, "雷达、红外和光学星间观测几何", "（d）"),
    ]
    for panel in panels:
        _panel(ax, *panel)

    _show_image(ax, images["ECI"], *panels[0][:4], pad_top=0.065)
    _show_image(ax, images["RTN"], *panels[1][:4], pad_top=0.065)
    _draw_sensor_coordinate_panel(ax, *panels[2][:4])
    _show_image(ax, images["scenario"], *panels[3][:4], pad_top=0.07, pad_bottom=0.018)

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    render()
