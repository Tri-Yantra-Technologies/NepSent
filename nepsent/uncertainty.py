"""Compare matched test predictions against the BGE-M3 MLP baseline."""

import numpy as np

from .data import checksum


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
