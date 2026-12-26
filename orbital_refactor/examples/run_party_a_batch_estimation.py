"""Run Party-A red-to-blue estimation from a complete-snapshot JSON file."""

from __future__ import annotations

import argparse
import json

from interfaces.party_a_batch import run_party_a_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Party-A red/blue truth JSON input.")
    parser.add_argument("--output", required=True, help="New output directory.")
    parser.add_argument("--scene-id")
    parser.add_argument(
        "--topology",
        choices=("ring", "chain", "star", "fully_connected"),
        default="ring",
        help="Fixed communication topology among red observer satellites.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=17)
    parser.add_argument(
        "--image-output-stride", type=int, default=1,
        help=(
            "Save raw/display observation images every N estimator frames; "
            "measurements and filtering still run every frame."
        ),
    )
    parser.add_argument(
        "--no-display-images",
        action="store_true",
        help="Skip display-only Tango-like satellite PNG generation.",
    )
    args = parser.parse_args()
    summary = run_party_a_batch(
        args.input,
        args.output,
        scene_id=args.scene_id,
        topology_policy=args.topology,
        random_seed=args.seed,
        image_size=args.image_size,
        generate_display_images=not args.no_display_images,
        image_output_stride=args.image_output_stride,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
