"""Replay a trained NepSent run on a verified partition using the CPU."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import HEADS
from .benchmark import Classifier, logits, score
from .data import CHECKSUMS, EMBEDDINGS, checksum, features, read_prepared


def read_run(folder, manifest=None):
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if manifest is not None and meta["data"] != manifest:
        raise ValueError("Run and prepared dataset manifests differ")
    embeddings, heads = meta["embeddings"], meta["heads"]
    if not heads or len(set(heads)) != len(heads) or not set(heads) <= set(HEADS):
        raise ValueError("Invalid classifier list")
    if not embeddings or any(k not in EMBEDDINGS or v != CHECKSUMS[EMBEDDINGS[k][0]]
                             for k, v in embeddings.items()):
        raise ValueError("Unrecognized embedding or checksum")
    with (folder / "results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scores = {(r["embedding"], r["head"]): r for r in rows}
    if len(scores) != len(rows) or set(scores) != set(product(embeddings, heads)):
        raise ValueError("Expected one score for each model in the run")
    return meta, scores


def restore(folder, meta, embedding, head):
    if embedding not in meta["embeddings"] or head not in meta["heads"]:
        raise ValueError("Model absent from run")
    name = f"{embedding}-{head}"
    path = folder / f"{name}.pt"
    # Older runs predate checkpoint hashes. Replay also verifies their test metrics.
    if "weights_sha256" in meta and meta["weights_sha256"].get(name) != checksum(path):
        raise ValueError(f"Checkpoint checksum mismatch for {name}")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = Classifier(EMBEDDINGS[embedding][2], head)
    model.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError(f"Non-finite weights in {name}")
    return model.eval()


def verify_score(observed, recorded):
    for field, value in observed.items():
        if not np.isclose(value, float(recorded[field]), atol=1e-6, rtol=0):
            raise ValueError(f"Test replay differs for {field}: {value} vs {recorded[field]}")


def evaluate(run, dataset, source, split, out, offline):
    ids, labels, parts, manifest = read_prepared(dataset)
    meta, recorded = read_run(run, manifest)
    indices = parts[split]
    row_ids, y = ids[indices], labels[indices]
    if len(np.unique(row_ids)) != len(indices):
        raise ValueError("Duplicate source IDs")
    out.mkdir(parents=True, exist_ok=False)
    summary = {"data": manifest, "split": split, "seed": meta["seed"], "rows": len(y),
               "metrics": {}, "predictions_sha256": {}}
    for embedding in meta["embeddings"]:
        vectors = torch.from_numpy(features(source, embedding, row_ids, offline))
        for head in meta["heads"]:
            model = restore(run, meta, embedding, head)
            values = logits(model, vectors, torch.arange(len(y)))
            probability = torch.sigmoid(values.double()).numpy()
            metrics = score(y, probability >= 0.5)
            name = f"{embedding}-{head}"
            if split == "test":
                verify_score(metrics, recorded[embedding, head])
            path = out / f"{name}.npz"
            np.savez(path, row_id=row_ids, label=y, probability=probability,
                     embedding=embedding, head=head, seed=meta["seed"], split=split,
                     samples_sha256=manifest["samples_sha256"])
            summary["predictions_sha256"][name] = checksum(path)
            summary["metrics"][name] = metrics
            print(f"{name} {split} accuracy {metrics['accuracy_pct']:.4f}%")
    (out / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Training directory including checkpoints")
    parser.add_argument("--dataset", type=Path, default=Path("data/binary"), help="Prepared split directory")
    parser.add_argument("--source", type=Path, default=Path("data/kaggle"), help="Kaggle v5 cache")
    parser.add_argument("--offline", action="store_true", help="Require cached vectors")
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="Partition to export (validation). Test replay checks training metrics.")
    parser.add_argument("--out", type=Path, required=True, help="New private directory for local predictions")
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
