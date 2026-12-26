"""Summarize training variation on one split and optional sensitivity to a row split."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .data import checksum
from .evaluate import read_run

METRICS = ("accuracy_pct", "macro_f1")


def settings(meta):
    return {k: meta[k] for k in ("max_epochs", "batch_size", "learning_rate", "device", "embeddings",
                                 "heads", "python", "torch", "numpy", "scikit_learn")}


def measures(rows):
    values = {}
    for (embedding, head), row in rows.items():
        accuracy, f1 = (float(row[key]) for key in METRICS)
        if not (0 <= accuracy <= 100 and 0 <= f1 <= 1):
            raise ValueError("Invalid accuracy or macro-F1")
        values[f"{embedding}-{head}"] = {"accuracy_pct": accuracy, "macro_f1": f1}
    return values


def seed_summary(runs):
    if len(runs) < 2:
        raise ValueError("Sample standard deviation requires at least two seeds")
    ref, _ = read_run(runs[0])
    seeds = {}
    hashes = {}
    for folder in runs:
        meta, rows = read_run(folder, ref["data"])
        seed = meta["seed"]
        if settings(meta) != settings(ref) or seed in seeds:
            raise ValueError("Expected identical training settings and distinct seeds")
        seeds[seed] = measures(rows)
        hashes[seed] = checksum(folder / "results.csv")
    summary = {}
    for model in seeds[ref["seed"]]:
        summary[model] = {}
        for key in METRICS:
            values = {s: scores[model][key] for s, scores in seeds.items()}
            summary[model][key] = {"by_seed": values, "mean": mean(values.values()),
                                   "sample_sd": stdev(values.values())}
    return {"data": ref["data"], "settings": settings(ref), "n_seeds": len(seeds),
            "results_sha256": hashes, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="Training directories on one fixed split, one per seed")
    parser.add_argument("--out", type=Path, required=True, help="New aggregate JSON file")
    args = parser.parse_args()
    result = seed_summary(args.runs)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
