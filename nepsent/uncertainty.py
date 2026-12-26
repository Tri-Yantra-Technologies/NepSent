"""Compare matched test predictions against the BGE-M3 MLP baseline."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from . import HEADS
from .data import EMBEDDINGS, checksum, read_prepared, text_groups

BASELINE = "bge_m3-mlp"
MODELS = [f"{e}-{h}" for e, h in product(EMBEDDINGS, HEADS)]


def aligned_predictions(folder, model, summary, ids, labels):
    """Join a prediction file to the verified, increasing source IDs of one split."""
    path = folder / f"{model}.npz"
    if checksum(path) != summary["predictions_sha256"][model]:
        raise ValueError(f"Prediction file changed for {model}")
    with np.load(path, allow_pickle=False) as data:
        if (data["samples_sha256"].item() != summary["data"]["samples_sha256"]
                or data["split"].item() != summary["split"] or data["seed"].item() != summary["seed"]
                or (data["embedding"].item(), data["head"].item()) != tuple(model.split("-"))):
            raise ValueError("Prediction keys do not match this evaluation")
        rows, y, p = data["row_id"], data["label"], data["probability"]
    if any(a.shape != ids.shape for a in (rows, y, p)) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid prediction count or probability")
    order = rows.argsort()
    if not np.array_equal(rows[order], ids) or not np.array_equal(y[order], labels):
        raise ValueError("Prediction IDs or labels differ from prepared rows")
    return (p[order] >= 0.5).astype(int)


# The eight joint outcomes (label, baseline, challenger) are sufficient for both metrics.
LABEL, BASE, OTHER = np.indices((2, 2, 2)).reshape(3, -1)


def joint_counts(labels, baseline, other, repeats, seed, groups=None):
    codes = 4 * labels + 2 * baseline + other
    observed = np.bincount(codes, minlength=8)
    rng = np.random.default_rng(seed)
    if groups is None:
        samples = rng.multinomial(len(codes), observed / len(codes), size=repeats)
    else:
        if groups.shape != codes.shape:
            raise ValueError("Expected one group per prediction")
        _, index = np.unique(groups, return_inverse=True)
        grouped = np.zeros((index.max() + 1, 8), dtype=int)
        np.add.at(grouped, (index, codes), 1)
        # Draw complete groups. Combining identical count vectors saves a large samples × groups array.
        profiles, freq = np.unique(grouped, axis=0, return_counts=True)
        samples = rng.multinomial(len(grouped), freq / len(grouped), size=repeats) @ profiles
    return np.vstack([observed, samples])


def accuracy_delta(counts):
    gains = (OTHER == LABEL).astype(int) - (BASE == LABEL)
    return 100 * (counts @ gains) / counts.sum(axis=1)


def interval(values):
    low, high = np.quantile(values[1:], [0.025, 0.975])
    return {"estimate": float(values[0]), "low": float(low), "high": float(high)}


def macro_f1_delta(counts):
    def macro(prediction):
        result = np.zeros(len(counts))
        for label in (0, 1):
            tp = counts[:, (LABEL == label) & (prediction == label)].sum(axis=1)
            denom = counts[:, LABEL == label].sum(axis=1) + counts[:, prediction == label].sum(axis=1)
            # Each class contributes half its F1. A class with zero support and predictions contributes 0.
            result += np.divide(tp, denom, out=np.zeros(len(counts)), where=denom != 0)
        return result

    return macro(OTHER) - macro(BASE)


def disagreement(labels, baseline, other):
    gains = int(np.count_nonzero((baseline != labels) & (other == labels)))
    losses = int(np.count_nonzero((baseline == labels) & (other != labels)))
    n = gains + losses
    p = binomtest(gains, n, p=0.5, alternative="two-sided").pvalue if n else 1.0
    return {"gains": gains, "losses": losses, "p": float(p)}


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.zeros(len(order))
    scaled = np.asarray(pvalues)[order] * np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted


def compare(evaluation, dataset, repeats, seed):
    ids, labels, parts, manifest = read_prepared(dataset)
    info = json.loads((evaluation / "evaluation.json").read_text(encoding="utf-8"))
    if info["data"] != manifest or info["split"] != "test":
        raise ValueError("Expected test predictions on the supplied split")
    if set(info["predictions_sha256"]) != set(MODELS):
        raise ValueError("All 12 models are required for the fixed comparison family")
    test = parts["test"]
    groups = text_groups(dataset)[test]
    y = labels[test]

    def predict(model):
        return aligned_predictions(evaluation, model, info, ids[test], y)

    baseline = predict(BASELINE)
    comparisons = {}
    for model in MODELS:
        if model == BASELINE:
            continue
        other = predict(model)
        result = disagreement(y, baseline, other)
        for unit, cluster in (("row", None), ("text", groups)):
            counts = joint_counts(y, baseline, other, repeats, seed, cluster)
            result[unit] = {"accuracy_pp": interval(accuracy_delta(counts)),
                            "macro_f1": interval(macro_f1_delta(counts))}
        comparisons[model] = result
    adjusted = holm([row["p"] for row in comparisons.values()])
    for row, p in zip(comparisons.values(), adjusted, strict=True):
        row["p_holm"] = float(p)
    return {"baseline": BASELINE, "training_seed": info["seed"], "samples_sha256": manifest["samples_sha256"],
            "test_rows": len(test), "test_groups": len(np.unique(groups)), "bootstrap_seed": seed,
            "draws": repeats, "confidence": 0.95, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True, help="Full test replay directory")
    parser.add_argument("--dataset", type=Path, default=Path("data/binary"), help="Prepared dataset")
    parser.add_argument("--repeats", type=int, default=10000, help="Bootstrap draws per comparison (10000)")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (42)")
    parser.add_argument("--out", type=Path, required=True, help="New aggregate JSON file")
    args = parser.parse_args()
    if args.repeats < 2 or args.seed < 0:
        parser.error("Use at least two draws and a nonnegative seed")
    results = compare(args.evaluation, args.dataset, args.repeats, args.seed)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
