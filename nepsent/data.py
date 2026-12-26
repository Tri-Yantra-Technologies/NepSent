"""Versioned source data and a single row mapping shared by all experiments."""

import csv
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

DATASET = "sameerwagle/sentimentanalysisnepalidataset"
VERSION = 5
CSV = "final_preprocessed.csv"
CHECKSUMS = {
    CSV: "dca190a94d867f91bb7c49db694e5779315da8de69492c35cc29c0210b21dee6",
    "emb_bge_m3.npy": "b0f0f091210ae2ca09e504b65c459583b0861b4fa14b15b027cffe1e5f4abb43",
    "emb_e5_base.npy": "41d9e89a1da31a2d41a08d2396b78dd07ccc9931de65611dc161a96dc0425a16",
    "emb_labse.npy": "329b9535306f9dc188b641ed86b5a29e5f053b67fcc82576e63640a8529c22e4",
    "emb_distiluse.npy": "e280a3e996f0642fede1a39afcd541a088b20a6f7d6a61497fbcf45d3b128e75",
}
# Filename, number of source rows and embedding dimension in Kaggle v5.
EMBEDDINGS = {
    "bge_m3": ("emb_bge_m3.npy", 102141, 1024),
    "labse": ("emb_labse.npy", 102140, 768),
    "e5_base": ("emb_e5_base.npy", 102141, 768),
    "distiluse": ("emb_distiluse.npy", 102140, 512),
}
MISSING_ROW = 46582
SPLITS = ("train", "validation", "test")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(folder, filename, offline):
    """Use only public, hash-verified assets. Never replace existing local files."""
    path = folder / filename
    if path.exists():
        if checksum(path) != CHECKSUMS[filename]:
            raise ValueError(f"Checksum mismatch for {path}. Use the unmodified Kaggle v5 file.")
        return path
    if offline:
        raise FileNotFoundError(f"Missing {path}. Provide Kaggle v5 files or omit --offline.")
    folder.mkdir(parents=True, exist_ok=True)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}/{filename}?datasetVersionNumber={VERSION}"
    print(f"Downloading {filename} from Kaggle v{VERSION}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        download = Path(tmp) / "download"
        with urllib.request.urlopen(url, timeout=120) as response, download.open("wb") as out:
            shutil.copyfileobj(response, out)
        if zipfile.is_zipfile(download):
            raw = Path(tmp) / filename
            with zipfile.ZipFile(download) as archive, archive.open(filename) as src, raw.open("wb") as out:
                shutil.copyfileobj(src, out)
            download = raw
        if checksum(download) != CHECKSUMS[filename]:
            raise ValueError(f"Unexpected response for {filename}. Check the v5 download and retry.")
        download.rename(path)
    return path


def load_binary(path):
    ids, texts, labels = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            text, label = row["preprocessed"], row["sentiment"]
            if index == MISSING_ROW and (text, label) != ("nan", "0"):
                raise ValueError("Unexpected v5 missing-text position")
            if label == "0":
                continue
            if label not in ("-1", "1") or not text.strip() or text == "nan":
                raise ValueError(f"Invalid binary data at row {index}")
            ids.append(index)
            texts.append(text)
            labels.append(int(label == "1"))
    if np.bincount(labels).tolist() != [34047, 34047]:
        raise ValueError("Unexpected v5 class balance")
    return np.array(ids), np.array(texts), np.array(labels)


def split_indices(texts, labels, mode, seed):
    def partition(indices, fraction):
        if mode == "grouped":
            splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
            a, b = next(splitter.split(indices, groups=texts[indices]))
            return indices[a], indices[b]
        return train_test_split(indices, test_size=fraction, stratify=labels[indices], random_state=seed)

    development, test = partition(np.arange(len(labels)), 0.2)
    train, validation = partition(development, 0.1)
    return dict(zip(SPLITS, (train, validation, test), strict=True))


def prepare(source, output, mode, seed, offline):
    ids, texts, labels = load_binary(source_file(source, CSV, offline))
    parts = split_indices(texts, labels, mode, seed)
    assignment = np.empty(len(ids), dtype=object)
    counts = {}
    for name, idx in parts.items():
        assignment[idx] = name
        neg, pos = np.bincount(labels[idx], minlength=2).tolist()
        counts[name] = {"negative": neg, "positive": pos}
    overlap = sum(len(set(texts[idx])) for idx in parts.values()) - len(set(texts))
    if mode == "grouped" and overlap:
        raise ValueError("Repeated text crossed a grouped split")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "samples.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_id", "text", "label", "split"])
        writer.writerows(zip(ids, texts, labels, assignment, strict=True))
    manifest = {
        "dataset": DATASET, "version": VERSION, "source_sha256": CHECKSUMS[CSV],
        "samples_sha256": checksum(path), "split": mode, "seed": seed,
        "counts": counts, "distinct_texts": len(set(texts)), "extra_split_memberships": overlap,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def text_groups(folder):
    """Map identical strings to the same local ID, independent of CSV ordering."""
    with (folder / "samples.csv").open(encoding="utf-8", newline="") as stream:
        texts = [row["text"] for row in csv.DictReader(stream)]
    groups = {text: i for i, text in enumerate(sorted(set(texts)))}
    return np.array([groups[text] for text in texts])


def read_prepared(folder):
    path = folder / "samples.csv"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != CHECKSUMS[CSV] or manifest["samples_sha256"] != checksum(path):
        raise ValueError("The prepared dataset changed. Prepare a fresh copy.")
    with path.open(encoding="utf-8", newline="") as stream:
        values = [(int(r["row_id"]), int(r["label"]), r["split"]) for r in csv.DictReader(stream)]
    ids, labels, names = map(np.array, zip(*values))
    parts = {name: np.flatnonzero(names == name) for name in SPLITS}
    if len(ids) != 68094 or not np.all(np.diff(ids) > 0) or ids.min() < 0 or ids.max() >= 102141:
        raise ValueError("Invalid source row IDs")
    if sum(map(len, parts.values())) != len(ids) or any(set(labels[i]) != {0, 1} for i in parts.values()):
        raise ValueError("Invalid split or class labels")
    return ids, labels, parts, manifest


def feature_indices(ids, nrows):
    # LaBSE and DistilUSE skipped a neutral 'nan' cell in the middle of the file.
    if np.any(ids == MISSING_ROW):
        raise ValueError("The missing neutral row cannot appear in binary data")
    return ids - (ids > MISSING_ROW) if nrows == 102140 else ids


def features(source, name, ids, offline):
    filename, nrows, width = EMBEDDINGS[name]
    matrix = np.load(source_file(source, filename, offline), mmap_mode="r", allow_pickle=False)
    if matrix.shape != (nrows, width) or matrix.dtype != np.float32:
        raise ValueError(f"Unexpected feature format for {name}")
    result = matrix[feature_indices(ids, nrows)]
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite embeddings in {name}")
    return result
