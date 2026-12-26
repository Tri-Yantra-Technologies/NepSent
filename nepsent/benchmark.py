"""Binary classifiers over frozen Kaggle embeddings."""

import csv
import json
import platform

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn

from . import HEADS
from .data import CHECKSUMS, EMBEDDINGS, checksum, features, read_prepared


class Classifier(nn.Module):
    def __init__(self, width, head):
        super().__init__()
        self.head = head
        self.project = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.3))
        if head == "residual":
            self.block = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 128))
        elif head == "transformer":
            self.block = nn.TransformerEncoderLayer(128, 4, 256, dropout=0.3, batch_first=True)
        elif head != "mlp":
            raise ValueError(head)
        self.output = nn.Linear(128, 1)

    def forward(self, vectors):
        x = self.project(vectors)
        if self.head == "residual":
            x = torch.relu(x + self.block(x))
        elif self.head == "transformer":
            # Each sentence has one vector, so the sequence length is one.
            x = self.block(x.unsqueeze(1)).squeeze(1)
        return self.output(x).squeeze(1)


def score(labels, predictions):
    result = {"accuracy_pct": float(100 * accuracy_score(labels, predictions))}
    p, r, f, _ = precision_recall_fscore_support(labels, predictions, labels=[1, 0], zero_division=0)
    for i, name in enumerate(("pos", "neg")):
        result.update({f"precision_{name}": float(p[i]), f"recall_{name}": float(r[i]),
                       f"f1_{name}": float(f[i])})
    result["macro_f1"] = float(f.mean())
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return result


@torch.inference_mode()
def logits(model, x, indices):
    model.eval()
    output = torch.cat([model(x[idx]) for idx in indices.split(1024)])
    if not torch.isfinite(output).all():
        raise ValueError("Non-finite prediction")
    return output


def fit(x, y, parts, head, path, args):
    torch.manual_seed(args.seed)
    model = Classifier(x.size(1), head).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train = parts["train"]
        order = train[torch.randperm(len(train), device=x.device)]
        for idx in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        val = parts["validation"]
        loss = loss_fn(logits(model, x, val), y[val]).item()
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        history.append({"epoch": epoch, "validation_loss": loss, "lr": optimizer.param_groups[0]["lr"]})
        schedule.step(loss)
        if loss < best:
            best, best_epoch = loss, epoch
            torch.save(model.state_dict(), path)
        elif epoch - best_epoch >= 5:
            break
    path.with_suffix(".json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    model.load_state_dict(torch.load(path, weights_only=True, map_location=x.device))
    test = parts["test"]
    predicted = (logits(model, x, test) >= 0).cpu().numpy().astype(int)
    return {"best_epoch": best_epoch, "epochs_run": epoch, **score(y[test].cpu().numpy(), predicted)}


def run(args, prepared=None):
    ids, labels, split, manifest = prepared if prepared is not None else read_prepared(args.dataset)
    embeddings = list(EMBEDDINGS) if args.embedding == "all" else [args.embedding]
    heads = HEADS if args.head == "all" else (args.head,)
    device = torch.device(args.device)
    parts = {k: torch.as_tensor(v, device=device) for k, v in split.items()}
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "data": manifest, "seed": args.seed, "max_epochs": args.epochs, "weights_sha256": {},
        "batch_size": args.batch_size, "learning_rate": args.lr, "device": str(device),
        "heads": heads, "embeddings": {name: CHECKSUMS[EMBEDDINGS[name][0]] for name in embeddings},
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "scikit_learn": sklearn.__version__,
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with (args.out / "results.csv").open("x", encoding="utf-8", newline="") as file:
        writer = None
        for embedding in embeddings:
            x = torch.from_numpy(features(args.source, embedding, ids, args.offline)).to(device)
            for head in heads:
                name = f"{embedding}-{head}"
                print(f"Training {name}", flush=True)
                result = fit(x, y, parts, head, args.out / f"{name}.pt", args)
                metadata["weights_sha256"][name] = checksum(args.out / f"{name}.pt")
                row = {"embedding": embedding, "head": head, **result}
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(f"{name}  accuracy {result['accuracy_pct']:.2f}%  macro-F1 {result['macro_f1']:.4f}",
                      flush=True)
            del x
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
