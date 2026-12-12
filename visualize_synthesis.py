"""Forced per-method previews using only aligned train/good pairs."""

from collections import Counter
import csv
import json
from pathlib import Path
import cv2
import imgaug
import numpy as np
import torch
from PIL import Image
from argparser import get_argparse, CATEGORIES
from salad_dataset import ImageFolderWithoutTargetWithSeg, read_mask, palette
from synthesis import METHODS, parts, synthesize


def read(path):
    with Image.open(path) as image:
        seg = read_mask(image, 6)
    if seg.shape != (6, 256, 256):
        raise ValueError(f"Expected 256x256 indexed map: {path}")
    return seg


def colored(seg):
    image = Image.fromarray(seg.argmax(0).numpy().astype("uint8"))
    image.putpalette(palette)
    return image


def profile(maps, cfg, root):
    """Normal train candidates only. Principal axis is modulo 180 degrees."""
    with (root / "normal_parts.csv").open("x", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image", "class", "support", "area", "x", "y", "axis_deg", "anisotropy"]
        )
        for path in maps:
            labels = read(path).argmax(0).byte().numpy()
            for cls, region, (x, y), support in parts(labels, cfg):
                m = cv2.moments(region)
                dx, dy = m["mu20"] - m["mu02"], 2 * m["mu11"]
                axis = np.degrees(np.arctan2(dy, dx)) / 2 % 180
                ratio = np.hypot(dx, dy) / max(1, m["mu20"] + m["mu02"])
                writer.writerow(
                    [path.name, cls, support, int(region.sum()), x, y, axis, ratio]
                )


def preview(cfg, category):
    root = (
        Path(cfg.output_dir)
        / (cfg.experiment or "preview")
        / "preview"
        / str(cfg.seed)
        / category
    )
    src = Path(category) / "train" / "good"
    maps = sorted((Path(cfg.mvtec_loco_seg_path) / src).glob("*.png"))
    if not maps:
        raise FileNotFoundError(Path(cfg.mvtec_loco_seg_path) / src)
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(vars(cfg), indent=2), encoding="utf8")
    profile(maps, cfg, root)
    torch.manual_seed(cfg.seed)
    imgaug.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    legacy = ImageFolderWithoutTargetWithSeg([], []).mask_fns
    methods = (
        list(METHODS)
        if cfg.anomaly_mode == "all"
        else ([] if cfg.anomaly_mode == "baseline" else [cfg.anomaly_mode])
    )
    if not cfg.new_only:
        methods = [f.__name__ for f in legacy] + methods
    selected = rng.permutation(len(maps))[: cfg.samples]
    rates = {}
    for name in methods:
        folder = root / name
        folder.mkdir()
        fn = next((f for f in legacy if f.__name__ == name), None)
        count = 0
        failures, retries, excluded_counts = Counter(), Counter(), Counter()
        with (folder / "samples.jsonl").open("x", encoding="utf8") as log:
            for i in selected:
                path = maps[i]
                seg = read(path)
                if fn:
                    donor = maps[rng.integers(len(maps))]
                    info = dict(donor=donor.name)
                    mask, excluded, out = fn(seg.clone(), read(donor), info)
                else:
                    mask, excluded, out, info = synthesize(seg, name, rng, cfg)
                    retries.update(info["rejected"])
                    excluded_counts.update(info["excluded"])
                diff = (seg != out).any(0)
                success = bool(diff.any())
                if not success:
                    failures[info.get("failure", "unchanged")] += 1
                    mask = torch.zeros_like(mask)
                    excluded = torch.zeros_like(excluded)
                count += success
                info.update(
                    image=path.name,
                    method=name,
                    success=success,
                    changed_pixels=int(diff.sum()),
                    mask_pixels=int(mask.sum()),
                )
                print(json.dumps(info), file=log)
                dest = folder / path.stem
                dest.mkdir()
                with Image.open(Path(cfg.mvtec_loco_path) / src / path.name) as rgb:
                    rgb.convert("RGB").save(dest / "rgb.png")
                colored(seg).save(dest / "normal.png")
                colored(out).save(dest / "anomaly.png")
                for key, tensor in [
                    ("mask", mask),
                    ("diff", diff),
                    ("recon_mask", 1 - excluded),
                ]:
                    Image.fromarray(tensor.byte().numpy() * 255).save(
                        dest / f"{key}.png"
                    )
        rates[name] = dict(
            successes=count, attempts=len(selected), rate=count / len(selected)
        )
        if not fn:
            rates[name]["failures"] = dict(failures)
            rates[name]["rejected_attempts"] = dict(retries)
            rates[name]["excluded_components"] = dict(excluded_counts)
    (root / "rates.json").write_text(json.dumps(rates, indent=2))
    print(category)
    for method, data in rates.items():
        print(
            f"  {method} {data['successes']}/{data['attempts']}",
            data.get("failures", {}),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    config = get_argparse(preview=True)
    for category in CATEGORIES if config.category == "all" else [config.category]:
        preview(config, category)
