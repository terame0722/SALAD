import argparse

from synthesis import METHODS

CATEGORIES = (
    "breakfast_box",
    "juice_bottle",
    "pushpins",
    "screw_bag",
    "splicing_connectors",
)


def get_argparse(argv=None, preview=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--category", default="screw_bag", help="category")
    parser.add_argument("-o", "--output_dir", default="./results/")
    parser.add_argument("-w", "--weights", default="models/teacher_medium.pth")
    parser.add_argument(
        "-i",
        "--imagenet_train_path",
        default="./data/imagenet/train",
    )
    parser.add_argument("--mvtec_loco_path", default="./data/mvtec_loco")
    parser.add_argument(
        "--mvtec_loco_seg_path",
        default="./data/mvtec_loco_composition_maps/",
    )
    parser.add_argument("-t", "--train_steps", type=int, default=70000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment")
    parser.add_argument(
        "--anomaly_mode", choices=("baseline", *METHODS, "all"), default="baseline"
    )
    parser.add_argument("--new_only", action="store_true")
    parser.add_argument("--new_probability", type=float, default=0.5)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.6, 1.5])
    parser.add_argument("--distances", type=float, nargs="+", default=[24, 48])
    parser.add_argument("--angles", type=float, nargs="+", default=[-90, -45, 45, 90])
    parser.add_argument(
        "--support_mode",
        choices=("strict", "adaptive"),
        default="strict",
        help="Require a uniform ring or allow contacts while protecting other parts",
    )
    parser.add_argument("--min_area", type=int, default=64)
    parser.add_argument("--max_fraction", type=float, default=0.12)
    parser.add_argument("--exclude_classes", type=int, nargs="+", default=[])
    parser.add_argument("--attempts", type=int, default=12)
    parser.add_argument("--min_change", type=float, default=0.2)
    if preview:
        parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args(argv)
    if args.new_only and args.anomaly_mode == "baseline":
        parser.error("--new_only requires a non-baseline mode")
    if not (
        0 <= args.seed < 2**32
        and args.train_steps >= 2
        and 0 <= args.new_probability <= 1
        and 0 <= args.min_change <= 1
        and 0 < args.max_fraction < 0.5
        and args.attempts > 0
        and args.min_area > 0
        and min(args.scales + args.distances) > 0
        and getattr(args, "samples", 1) > 0
    ):
        parser.error("invalid synthesis settings")
    return args
