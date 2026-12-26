"""Summarize training variation on one split and optional sensitivity to a row split."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from .data import SPLITS, checksum, read_prepared, text_groups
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


def overlaps(parts, groups):
    seen = {key: set(groups[parts[key]]) for key in SPLITS}
    return {f"{a}_{b}": len(seen[a] & seen[b]) for a, b in combinations(SPLITS, 2)}


def split_sensitivity(grouped, dataset, row_run, row_dataset):
    ids, y, parts, manifest = read_prepared(dataset)
    row_ids, row_y, row_parts, row_manifest = read_prepared(row_dataset)
    meta, rows = read_run(row_run, row_manifest)
    seed = meta["seed"]
    if (grouped["data"] != manifest or manifest["split"] != "grouped" or row_manifest["split"] != "row"
            or manifest["seed"] != row_manifest["seed"] or seed not in grouped["results_sha256"]
            or grouped["settings"] != settings(meta)):
        raise ValueError("Expected matching training settings, seeds and grouped/row manifests")
    groups = text_groups(dataset)
    if not ((ids == row_ids).all() and (y == row_y).all() and (groups == text_groups(row_dataset)).all()):
        raise ValueError("The two datasets must contain the same labeled source rows")
    shared = overlaps(parts, groups)
    if any(shared.values()):
        raise ValueError("Duplicate texts crossed a grouped partition")
    scores = measures(rows)
    differences = {}
    for model, values in scores.items():
        differences[model] = {k: v - grouped["summary"][model][k]["by_seed"][seed]
                              for k, v in values.items()}
    return {"data": row_manifest, "training_seed": seed, "results_sha256": checksum(row_run / "results.csv"),
            "shared_texts": {"grouped": shared, "row": overlaps(row_parts, groups)},
            "row_scores": scores, "row_minus_grouped": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="Training directories on one fixed split, one per seed")
    parser.add_argument("--row-run", type=Path, help="Optional run on stratified rows, matching one seed")
    parser.add_argument("--dataset", type=Path, default=Path("data/binary"), help="Prepared grouped split")
    parser.add_argument("--row-dataset", type=Path, default=Path("data/row"), help="Prepared row split")
    parser.add_argument("--out", type=Path, required=True, help="New aggregate JSON file")
    args = parser.parse_args()
    result = seed_summary(args.runs)
    if args.row_run:
        result["sensitivity"] = split_sensitivity(result, args.dataset, args.row_run, args.row_dataset)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
