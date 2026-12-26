"""Prepare the NepSent dataset or run the embedding comparison."""

import argparse
import math
from pathlib import Path

from . import HEADS
from .data import EMBEDDINGS, prepare


def main():
    parser = argparse.ArgumentParser(prog="python -m nepsent", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="Export the labeled binary CSV and split manifest")
    train = commands.add_parser("run", help="Train heads and compare held-out metrics")
    for command in (build, train):
        command.add_argument("--source", type=Path, default=Path("data/kaggle"),
                             help="Kaggle v5 cache or mounted directory (data/kaggle)")
        command.add_argument("--dataset", type=Path, default=Path("data/binary"),
                             help="Prepared dataset directory (data/binary)")
        command.add_argument("--offline", action="store_true", help="Never download missing files")
    build.add_argument("--seed", type=int, default=42, help="Split seed (42)")
    train.add_argument("--seed", type=int, nargs="+", default=[42],
                       help="Distinct training seeds (42). Multiple seeds create seed-N subdirectories.")
    build.add_argument("--split", choices=["grouped", "row"], default="grouped",
                       help="Keep matching texts together (default) or stratify individual rows")
    train.add_argument("--out", type=Path, default=Path("runs/benchmark"), help="New run directory")
    train.add_argument("--embedding", choices=[*EMBEDDINGS, "all"], default="bge_m3",
                       help="Frozen embedding to load (bge_m3)")
    train.add_argument("--head", choices=[*HEADS, "all"], default="mlp", help="Classifier (mlp)")
    train.add_argument("--epochs", type=int, default=30, help="Maximum epochs (30)")
    train.add_argument("--batch-size", type=int, default=64, help="Training batch size (64)")
    train.add_argument("--lr", type=float, default=0.001, help="Adam learning rate (0.001)")
    train.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu",
                       help="PyTorch device (cpu)")
    args = parser.parse_args()
    seeds = [args.seed] if args.command == "prepare" else args.seed
    if len(set(seeds)) != len(seeds):
        parser.error("Training seeds must be distinct")
    if not all(0 <= seed < 2**32 for seed in seeds):
        parser.error("Seed must fit an unsigned 32-bit integer")
    if args.command == "prepare":
        if args.dataset.exists():
            parser.error("Choose a new --dataset directory to avoid overwriting data")
        prepare(args.source, args.dataset, args.split, args.seed, args.offline)
    else:
        from .benchmark import run
        if args.out.exists():
            parser.error("Choose a new --out directory for each run")
        if min(args.epochs, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("Epochs, batch size and learning rate must be positive")
        from .data import read_prepared
        prepared = read_prepared(args.dataset)
        if len(seeds) > 1:
            args.out.mkdir(parents=True)
        for seed in seeds:
            folder = args.out / f"seed-{seed}" if len(seeds) > 1 else args.out
            job = argparse.Namespace(**{**vars(args), "seed": seed, "out": folder})
            run(job, prepared)


if __name__ == "__main__":
    main()
