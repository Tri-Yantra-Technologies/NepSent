"""Replay a trained NepSent run on a verified partition using the CPU."""

import csv
import json
from itertools import product

import torch

from . import HEADS
from .benchmark import Classifier
from .data import CHECKSUMS, EMBEDDINGS, checksum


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
