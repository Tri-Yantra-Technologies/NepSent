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
