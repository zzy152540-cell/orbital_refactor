from __future__ import annotations

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from adapters.tango_like_physical_frontend import (
    build_tango_like_model,
    simulate_tango_like_physical_epoch,
)
from orbital_core.attitude import small_angle_quaternion_wxyz


OUTPUT_STEM = Path(__file__).resolve().parent / "图3-9_三模态观测仿真结果"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def _font(size: float):
    return font_manager.FontProperties(fname=FONT_BOLD, size=size)


def _build_physical_epoch():
    """Generate one resolved view with the project's physical satellite model."""
    return simulate_tango_like_physical_epoch(
        timestamp=0.0,
        observer_id="observer",
        target_id="target",
        observer_state=np.zeros(6),
        target_state=np.array([10.0, 0.08, -0.05, -0.025, 0.02, 0.0]),
        sensor_quaternion_i2b_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        target_quaternion_i2b_wxyz=small_angle_quaternion_wxyz(
            np.array([0.35, 0.65, 1.10]),
        ),
        target_angular_velocity_body_radps=np.array([0.015, 0.025, 0.04]),
        model=build_tango_like_model(),
        random_seed=0,
    )


def render():
    epoch = _build_physical_epoch()
    panels = (
        ("光学观测", epoch.raw_frames["OPTICAL"].data, "gray"),
        ("红外观测", epoch.raw_frames["INFRARED"].data, "inferno"),
        ("雷达观测", epoch.raw_frames["RADAR"].data, "gray"),
    )

    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), facecolor="white")
    fig.subplots_adjust(left=0.018, right=0.982, top=0.88, bottom=0.025, wspace=0.08)

    for axis, (title, values, cmap) in zip(axes, panels):
        axis.imshow(values, origin="upper", cmap=cmap, interpolation="nearest")
        axis.set_title(title, fontproperties=_font(18), pad=10)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#cbd5e1")
            spine.set_linewidth(0.9)

    fig.savefig(
        OUTPUT_STEM.with_suffix(".png"), dpi=240,
        bbox_inches="tight", pad_inches=0.06,
    )
    fig.savefig(
        OUTPUT_STEM.with_suffix(".svg"),
        bbox_inches="tight", pad_inches=0.06,
    )
    plt.close(fig)


if __name__ == "__main__":
    render()
