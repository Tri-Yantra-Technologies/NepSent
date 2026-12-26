# NepSent statistical comparison and experiment index

**BGE-M3 led the four embeddings with each classifier when averaged over three training seeds.** The MLP and Transformer averaged 88.329% and 88.324% accuracy. On seed 42 the Transformer gained 21 correct decisions over the MLP on 13,612 examples. Its 95% interval spans both a small loss and a small gain. This comparison gives little reason to prefer one of those two heads on accuracy alone.

[Run the analysis](#reproduce-the-analysis) · [Experiment index](#experiment-index) · [Dataset card](dataset.md) · [Published study and citation](../README.md#citation)

These are follow-up measurements on the public Kaggle v5 vectors. The [paper's Table 2](../results/paper-table-2.csv) reported **82.49%** for BGE-M3 with an MLP. The original binary split IDs and checkpoints were unavailable. The current implementation corrects vector alignment and groups identical text. Its scores cannot establish a gain over the paper.

## Training variation

We held the grouped split fixed at seed 42 and changed the training seed to 42, 43 and 44. Each model trains on 49,031 rows. Validation loss on 5,451 rows determines the checkpoint. The test set contains 6,940 negative and 6,672 positive examples. Each cell below gives the mean and sample standard deviation across the three seeds. Accuracy uses percent and macro-F1 uses a 0–1 scale. These spreads describe training variation on one partition.

| Model | Accuracy (%) | Macro-F1 |
|---|---:|---:|
| BGE-M3 · MLP | 88.329 ± 0.137 | 0.88318 ± 0.00136 |
| BGE-M3 · Residual MLP | 88.255 ± 0.127 | 0.88241 ± 0.00118 |
| BGE-M3 · Transformer | 88.324 ± 0.147 | 0.88318 ± 0.00144 |
| LaBSE · MLP | 85.958 ± 0.089 | 0.85942 ± 0.00078 |
| LaBSE · Residual MLP | 85.682 ± 0.048 | 0.85664 ± 0.00040 |
| LaBSE · Transformer | 85.858 ± 0.191 | 0.85831 ± 0.00186 |
| mE5-base · MLP | 85.547 ± 0.096 | 0.85524 ± 0.00103 |
| mE5-base · Residual MLP | 85.405 ± 0.245 | 0.85390 ± 0.00260 |
| mE5-base · Transformer | 84.364 ± 0.008 | 0.84327 ± 0.00037 |
| DistilUSE · MLP | 72.194 ± 0.325 | 0.72193 ± 0.00325 |
| DistilUSE · Residual MLP | 72.091 ± 0.371 | 0.72015 ± 0.00432 |
| DistilUSE · Transformer | 72.343 ± 0.419 | 0.72328 ± 0.00428 |

## Paired test results

For this follow-up we used the paper's best configuration, **BGE-M3 with an MLP**, as the common reference for the 11 other configurations. The grouped seed-42 results were already public when we chose this comparison. Treat the analysis as exploratory.

Each row gives the challenger minus the reference at training seed 42. Accuracy differences use percentage points (pp). The intervals below resample whole text groups. The [full comparison](../results/paired-seed42.json) includes row-resampled intervals and the numbers of gains and losses.

| Challenger | Accuracy Δ (pp) | 95% interval (pp) | Macro-F1 Δ | Holm p |
|---|---:|---:|---:|---:|
| BGE-M3 · Residual MLP | -0.081 | -0.419 to +0.257 | -0.00072 | 0.876 |
| BGE-M3 · Transformer | +0.154 | -0.220 to +0.529 | +0.00163 | 0.876 |
| LaBSE · MLP | -2.270 | -2.822 to -1.719 | -0.02281 | 4.88e-15 |
| LaBSE · Residual MLP | -2.674 | -3.239 to -2.108 | -0.02675 | 1.06e-19 |
| LaBSE · Transformer | -2.395 | -2.961 to -1.821 | -0.02389 | 7.39e-16 |
| mE5-base · MLP | -2.872 | -3.417 to -2.343 | -0.02889 | 4.86e-24 |
| mE5-base · Residual MLP | -3.188 | -3.740 to -2.637 | -0.03205 | 5.99e-29 |
| mE5-base · Transformer | -3.952 | -4.504 to -3.387 | -0.03992 | 2.51e-41 |
| DistilUSE · MLP | -15.846 | -16.667 to -15.034 | -0.15831 | 3.82e-305 |
| DistilUSE · Residual MLP | -15.971 | -16.793 to -15.158 | -0.16000 | 2.3e-304 |
| DistilUSE · Transformer | -16.287 | -17.099 to -15.478 | -0.16294 | 1.76e-316 |

The BGE-M3 Transformer recovered **343** of the MLP's errors and missed **322** examples the MLP got right. Its accuracy difference was **+0.154 pp**, with a 95% text-group interval of **−0.220 to +0.529 pp**. Its macro-F1 difference was +0.00163, with an interval of −0.00211 to +0.00538. The data do not establish equivalence either.

### How to read the intervals and tests

- For each model, join predictions to the same ordered source IDs and check labels, partition, seed and sample digest. The threshold is 0.5. Macro-F1 averages both binary classes and assigns zero F1 to a class with a zero denominator.
- Use 10,000 paired bootstrap draws with RNG seed 42. Each draw samples 13,612 rows with replacement or samples 13,604 distinct text groups with replacement. A group draw takes all copies together, so its row count can vary. Each draw keeps the two predictions and label together. The implementation samples counts of identical joint outcomes for efficiency.
- Report the 2.5th and 97.5th percentiles for each difference separately. These are pointwise intervals conditional on the fitted models. They omit variation from retraining and from selecting a different partition.
- The two-sided exact McNemar test uses the binomial distribution with probability 0.5 on discordant rows. The Holm adjustment covers the 11 accuracy tests. These p-values assume independent rows. Repeated texts can violate that assumption, so use the group intervals to check sensitivity. No hypothesis tests were applied to macro-F1 or across partitions.

## Split sensitivity

We repeated all 12 configurations at training seed 42 on stratified individual rows with split seed 42. The row split contains 49,027 training, 5,448 validation and 13,619 test rows. Exact strings define the groups. Each count below is the size of a pairwise intersection of distinct text sets.

| Split | Train and validation | Train and test | Validation and test |
|---|---:|---:|---:|
| Grouped | 0 | 0 | 0 |
| Stratified rows | 12 | 24 | 5 |

The row split changed accuracy by −0.735 to +0.625 pp across the grid. For BGE-M3 with an MLP the change was −0.075 pp. Training and test membership both changed, so these differences cannot isolate the effect of repeated text. We used descriptive differences only. [See every split difference and seed result](../results/sensitivity.json).

## Reproduce the analysis

Start in a fresh checkout with Python 3.11. The [setup guide](../CONTRIBUTING.md#setup) includes installation and [manual downloads](../CONTRIBUTING.md#data-files). A complete run trains 48 classifiers. Reuse prepared splits or completed training directories by skipping their creation commands. Use fresh output paths for new runs.

### 1. Train on two partitions

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2
python -m nepsent prepare --split grouped --seed 42 --dataset data/binary
python -m nepsent prepare --split row --seed 42 --dataset data/row
python -m nepsent run --dataset data/binary --embedding all --head all \
  --seed 42 43 44 --device cpu --epochs 30 --batch-size 64 --lr 0.001 --out runs/grouped
python -m nepsent run --dataset data/row --embedding all --head all \
  --seed 42 --device cpu --epochs 30 --batch-size 64 --lr 0.001 --out runs/row
```

### 2. Verify checkpoints

```bash
python -m nepsent.evaluate --run runs/grouped/seed-42 --split validation --out runs/validation
for seed in 42 43 44; do
  python -m nepsent.evaluate --run "runs/grouped/seed-$seed" --split test --out "runs/test-$seed"
done
python -m nepsent.evaluate --run runs/row --dataset data/row --split test --out runs/test-row
```

Each replay verifies the prepared manifest, source embeddings and model structure. Current runs record checkpoint hashes. The original runs predate these hashes, so the extra byte-level check applies only to new runs. Load trusted local checkpoints only. Test replay checks every confusion count and score within 0.000001 absolute tolerance. All 48 reference models passed. The validation export reads only validation features. Keep `.npz` row predictions, their associated `evaluation.json`, histories and weights under ignored `runs/`.

### 3. Compare models and summarize seeds

```bash
python -m nepsent.uncertainty --evaluation runs/test-42 --seed 42 --repeats 10000 --out runs/paired.json
python -m nepsent.experiments --runs runs/grouped/seed-42 runs/grouped/seed-43 runs/grouped/seed-44 \
  --row-run runs/row --out runs/sensitivity.json
```

Compare the JSON outputs to the files below. The reference used CPU, Python 3.11.14, PyTorch 2.10.0, NumPy 2.4.2, SciPy 1.17.1 for statistical tests and scikit-learn 1.8.0. Different hardware and numerical libraries may change training results. A matching sample hash is essential before comparing predictions.

### Analysis options

Use `python -m nepsent.<module> --help` for each module. [Training options](../README.md#command-line-reference) are separate.

| Module | Option | Meaning |
|---|---|---|
| All three | `--out PATH` | Required fresh destination. Evaluation creates a directory. The other two create a JSON file in an existing directory. |
| All three | `--dataset DIR` | Prepared grouped data, default `data/binary`. For evaluation of a row run, select its dataset. The seed summary reads this only with `--row-run`. |
| `evaluate` | `--run DIR` | Required training directory with run record, results and checkpoints. |
| `evaluate` | `--source DIR`, `--offline` | Read vectors from the cache, default `data/kaggle`. Offline mode requires all selected vectors there. |
| `evaluate` | `--split NAME` | Export `validation` by default or replay and verify `test`. |
| `uncertainty` | `--evaluation DIR` | Required complete test replay for all 12 configurations. |
| `uncertainty` | `--seed N`, `--repeats N` | Bootstrap seed, default 42, and draws, default 10,000 with minimum 2. |
| `experiments` | `--runs DIR ...` | At least two training runs with one split, distinct training seeds and matching settings. |
| `experiments` | `--row-run DIR`, `--row-dataset DIR` | Optionally add a matched training seed on a stratified split, default data path `data/row`. |

## Experiment index

| Experiment | Inputs and commands | Aggregate records |
|---|---|---|
| Original study | [Paper and dataset citations](../citations.bib) · [source history](../notebooks/archive/README.md) | [Table 2](../results/paper-table-2.csv) |
| Grouped seed 42 | [Benchmark revision](https://github.com/Tri-Yantra-Technologies/NepSent/tree/e1fff233634fc2ee63fe14c86649ff17875ca683) · [training](#1-train-on-two-partitions) | [Manifest](../results/grouped-seed42.json) · [scores](../results/grouped-seed42.csv) |
| Training variation | [Multi-seed revision](https://github.com/Tri-Yantra-Technologies/NepSent/tree/d4ab51339acdf3c17ebb169d02d0f0adaff6f674) · [training](#1-train-on-two-partitions) | [Seed 43](../results/grouped-seed43.csv) · [seed 44](../results/grouped-seed44.csv) · [manifest and summary](../results/sensitivity.json) |
| Row split | [Training configuration](#1-train-on-two-partitions) · [overlap calculation](../nepsent/experiments.py) | [Seed 42](../results/row-seed42.csv) · [row manifest and deltas](../results/sensitivity.json) |
| Paired tests and seed summary | [Analysis revision](https://github.com/Tri-Yantra-Technologies/NepSent/tree/9ae8957d57c6a566f32eb80a971360a75114cba2) · [checkpoint replay](#2-verify-checkpoints) · [analysis](#3-compare-models-and-summarize-seeds) | [Intervals and p-values](../results/paired-seed42.json) · [seed and split results](../results/sensitivity.json) |

[Offline consistency tests](../tests/test_experiments.py) check the four result file hashes and reconcile the published differences with the score tables. The [team's independent checks and figures](../CONTRIBUTING.md#prashant-manandhar) are planned separately. The current analysis uses the shared exact-text grouping definition. [Dataset audit](../CONTRIBUTING.md#samir-wagle) and [embedding diagnostics](../CONTRIBUTING.md#reewaj-khanal) remain independent workstreams.
