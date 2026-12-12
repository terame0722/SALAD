"""Experiment isolation, final metrics and matched-seed comparisons."""

import json
from pathlib import Path
import pandas as pd
from argparser import CATEGORIES

METRICS = [
    "logical",
    "structural",
    "overall",
    "composition",
    "comp_logical",
    "comp_structural",
]


def directory(cfg, training=False):
    root = Path(cfg.output_dir)
    arm = cfg.anomaly_mode + ("_only" if cfg.new_only else "")
    path = root / (cfg.experiment or "ablation") / arm / str(cfg.seed) / cfg.category
    if (
        not training
        and not cfg.experiment
        and cfg.anomaly_mode == "baseline"
        and not path.exists()
    ):
        return root / cfg.category  # original pretrained layout
    if training:
        path.mkdir(parents=True, exist_ok=False)
        (path / "config.json").write_text(
            json.dumps(vars(cfg), indent=2), encoding="utf8"
        )
    return path


def save_stats(path, seconds, attempts, successes, steps):
    total = sum(attempts.values())
    stats = dict(
        seconds=seconds,
        attempts=total,
        successes=sum(successes.values()),
        success_rate=sum(successes.values()) / total if total else None,
        gate_rate=total / steps,
        changed_rate=sum(successes.values()) / steps,
        by_method={m: [successes[m], n] for m, n in attempts.items()},
    )
    (path / "training.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


def record(path, cfg, auc, comp, details, stage):
    settings = path / "config.json"
    config = (
        json.loads(settings.read_text(encoding="utf8"))
        if settings.exists()
        else vars(cfg)
    )
    stats = path / "training.json"
    row = json.loads(stats.read_text(encoding="utf8")) if stats.exists() else {}
    row.update(
        experiment=config["experiment"]
        or ("ablation" if settings.exists() else "pretrained"),
        method=config["anomaly_mode"] + ("_only" if config["new_only"] else ""),
        seed=config["seed"],
        category=config["category"],
        overall=auc,
        composition=comp,
        logical=details["All Logical"],
        structural=details["All Struct"],
        comp_logical=details["Comp Logical"],
        comp_structural=details["Comp Struct"],
        settings=json.dumps(config),
        invocation=json.dumps(vars(cfg)),
    )
    pd.DataFrame([row]).to_csv(path / f"{stage}.csv", index=False, mode="x")


def summarize(root, stage):
    files = list(Path(root).glob(f"*/*/*/{stage}.csv"))
    if not files:
        raise ValueError("No matching results")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["experiment", "seed", "category"]
    base = data[data.method == "baseline"][keys + METRICS]
    joined = data.merge(
        base, on=keys, how="left", suffixes=("", "_base"), validate="many_to_one"
    )
    columns = METRICS.copy()
    for name in METRICS:
        joined[name + "_delta"] = joined[name] - joined[name + "_base"]
        columns.append(name + "_delta")
    groups = ["experiment", "seed", "method"]
    rows = joined[groups + ["category"] + columns].copy()
    for key, frame in joined.groupby(groups):
        if len(frame) == 5 and set(frame.category) == set(CATEGORIES):
            means = frame[columns].mean(skipna=False)
            rows.loc[len(rows)] = [*key, "mean5", *means]
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--stage", choices=["final", "evaluation"], default="final")
    args = parser.parse_args()
    print(summarize(args.root, args.stage).to_csv(index=False), end="")
