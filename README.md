# NepSent

**Which sentence embedding works best for binary Nepali sentiment analysis?** In the NCCI study, BGE-M3 ranked first with all three classifiers. The highest reported accuracy was **82.49% with a simple MLP**. This repository lets you use the labeled dataset independently or compare all 12 embedding and classifier pairs on the same examples.

[Read the paper](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf) · [NCCI 2025](https://ncci.ku.edu.np/archive/2025) · [Get the data](#prepare-the-dataset) · [Run the benchmark](#run-the-benchmark) · [CLI options](#command-line-reference) · [Cite this work](#citation)

**Team TYT** · [Abiral Adhikari](https://github.com/abiral-adhikari) · [Samir Wagle](https://github.com/SamirWagle) · [Reewaj Khanal](https://github.com/reewajkhanalrk10) · [Prashant Manandhar](https://github.com/Eemayas)

All four authors contributed equally to this work. Department of Computer Science and Engineering, Kathmandu University, Dhulikhel, Nepal.

## Develop with the team

[Contributor guide and tasks](CONTRIBUTING.md) · [Team members](CONTRIBUTORS.md) · [Run the binary notebook](notebooks/NepSent.ipynb) · [Download the five dataset files](CONTRIBUTING.md#data-files)

The guide includes a starting task for each contributor, links to source files, test commands and instructions for opening a pull request. All required inputs are available without access to the authors’ private accounts.

## Results

### Published comparison

Test accuracy (%) from [Table 2 of the paper](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf#page=3). The embeddings stay frozen while the classifier changes.

| Embedding | MLP | Residual MLP | Transformer |
|---|---:|---:|---:|
| BGE-M3 | **82.49** | **82.13** | **81.25** |
| LaBSE | 80.86 | 80.63 | 79.73 |
| mE5-base | 80.26 | 80.31 | 79.51 |
| DistilUSE | 70.83 | 70.75 | 71.72 |

With the MLP held fixed, BGE-M3 led DistilUSE by **11.66 percentage points**. With BGE-M3 held fixed, the gap between the highest and lowest classifiers was **1.24 points**. For this benchmark, the choice of embedding mattered more than classifier complexity.

[Published precision, recall and F1 for each class](results/paper-table-2.csv)

### Repository benchmark

These are separate measurements from the implementation here. We trained all 12 combinations on the Kaggle v5 vectors and evaluated each on the same 13,612 test rows. Exact duplicate texts stay in one partition.

| Embedding | MLP | Residual MLP | Transformer |
|---|---:|---:|---:|
| BGE-M3 | **88.31** | **88.23** | **88.47** |
| LaBSE | 86.04 | 85.64 | 85.92 |
| mE5-base | 85.44 | 85.12 | 84.36 |
| DistilUSE | 72.47 | 72.34 | 72.02 |

BGE-M3 led every column again. The Transformer edged the MLP by 0.16 points with BGE-M3 on this split. This is one seed. The original binary split IDs, exact head definitions and training checkpoints were unavailable. The grouped split and corrected vector alignment make this a new benchmark. The difference between the tables cannot be attributed to any single change.

[Per-class metrics and confusion counts](results/grouped-seed42.csv) · [Run settings and checksums](results/grouped-seed42.json) · [Dataset card](docs/dataset.md)

### How stable is the ranking?

BGE-M3 led each classifier on average across three training seeds. Its MLP averaged **88.329%** accuracy and its Transformer **88.324%**. On seed 42 the Transformer gained 21 correct decisions over the MLP on 13,612 test rows. The 95% paired bootstrap interval for that difference spans **−0.220 to +0.529 percentage points** when repeated text is resampled together.

[Statistical report](docs/statistics.md) · [Experiment index](docs/statistics.md#experiment-index) · [Run all 48 fits and replay checkpoints](docs/statistics.md#reproduce-the-analysis) · [Analysis flags](docs/statistics.md#analysis-options)

## Prepare the dataset

Use Python 3.11. The commands below assume Bash on macOS or Linux. Run them from the repository root after cloning.

```bash
git clone https://github.com/Tri-Yantra-Technologies/NepSent.git
cd NepSent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
python -m nepsent prepare
```

This downloads only [`final_preprocessed.csv` from Kaggle](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset?select=final_preprocessed.csv), verifies its SHA-256 and writes two local files. You can stop here if you need only the dataset.

| File | Contents |
|---|---|
| `data/binary/samples.csv` | 68,094 rows with `row_id,text,label,split`. Label `0` means negative and `1` means positive. |
| `data/binary/manifest.json` | Source version, checksums, seed, class counts and split information. |

The source contains 34,047 rows per class across negative, neutral and positive sentiment. Preparation drops neutral rows and maps the remaining labels to zero and one. The default split has 49,031 training, 5,451 validation and 13,612 test rows. Read the [dataset card](docs/dataset.md) for annotation, duplicate counts, row alignment and usage terms.

To load the training partition in another project using just Python’s standard library, run this from the repository root.

```python
import csv
from pathlib import Path

with Path("data/binary/samples.csv").open(encoding="utf-8", newline="") as file:
    train = [(row["text"], int(row["label"])) for row in csv.DictReader(file)
             if row["split"] == "train"]
print(len(train))
```

## Run the benchmark

Install the training dependencies in the same environment. The tests use small synthetic inputs and do not fetch data.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Start with BGE-M3 and the MLP.** This trains the classifier on the supplied frozen vectors. A GPU and a Hugging Face account are optional.

```bash
python -m nepsent run --embedding bge_m3 --head mlp --out runs/bge-mlp
```

**Run all 12 configurations.** Allow about 1.4 GB for the CSV and four feature files, plus space for dependencies, prepared data and checkpoints. To match the reference CPU configuration, set the thread limits below.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
python -m nepsent run --embedding all --head all --device cpu \
  --epochs 30 --batch-size 64 --lr 0.001 --seed 42 --out runs/comparison
```

**Inspect the results.** Each combination gets its own `.pt` checkpoint and `.json` validation history. The run directory also contains `run.json` and `results.csv`. The latter records accuracy in percent, class metrics and macro-F1 on a 0–1 scale, and the four confusion counts.

```bash
python - <<'PY'
import csv
with open("runs/comparison/results.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
for row in sorted(rows, key=lambda r: float(r["accuracy_pct"]), reverse=True):
    print(f"{row['embedding']:10} {row['head']:12} "
          f"{float(row['accuracy_pct']):6.2f}%  macro-F1 {float(row['macro_f1']):.4f}")
PY
```

Use a **new directory** for every preparation and training run. To compare a stratified row split, run the following commands separately. This setting allows repeated text to cross partitions.

```bash
python -m nepsent prepare --split row --dataset data/row
python -m nepsent run --dataset data/row --embedding all --head all --out runs/row
```

### Kaggle or offline use

Mount [version 5 of the dataset](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset/versions/5) or download the files listed in the [dataset card](docs/dataset.md) into one folder. Set `SOURCE` to that folder. Keep output paths on writable storage. On Kaggle, run from a checkout of this repository in `/kaggle/working`.

```bash
SOURCE=/kaggle/input/sentimentanalysisnepalidataset
python -m nepsent prepare --source "$SOURCE" --offline --dataset data/mounted
python -m nepsent run --source "$SOURCE" --offline --dataset data/mounted \
  --embedding all --head all --out runs/mounted
```

A checksum error means a file differs from the pinned release. Check the Kaggle version and exact filename. The code leaves existing files untouched. LaBSE and DistilUSE omit a row in the middle of the source. The loader accounts for it before looking up features. Truncating the other arrays would shift the text and label pairs.

## Command-line reference

Use `python -m nepsent --help`, `python -m nepsent prepare --help` or `python -m nepsent run --help`. Each accepts `-h` or `--help` to display options and exit.

| Flag | Command | Default | Purpose |
|---|---|---|---|
| `--source DIR` | Both | `data/kaggle` | Read or cache the versioned source files. |
| `--dataset DIR` | Both | `data/binary` | Create this directory during preparation. Load it during training. |
| `--offline` | Both | Off | Require local files and disable downloads. |
| `--seed N` | Both | `42` | Set the split seed for preparation or the model and batch-order seed for training. Use a nonnegative 32-bit integer. For training, pass `--seed 42 43 44` to reuse one split and create a separate `seed-N/` directory for each distinct seed under `--out`. A single seed writes directly to `--out`. |
| `--split MODE` | Prepare | `grouped` | Group identical texts or use `row` for stratified random rows. |
| `--embedding NAME` | Run | `bge_m3` | Choose `bge_m3`, `labse`, `e5_base`, `distiluse` or `all`. |
| `--head NAME` | Run | `mlp` | Choose `mlp`, `residual`, `transformer` or `all`. |
| `--out DIR` | Run | `runs/benchmark` | Create a new directory for metrics and checkpoints. |
| `--epochs N` | Run | `30` | Maximum training epochs per classifier, at least 1. |
| `--batch-size N` | Run | `64` | Number of examples per optimizer step, at least 1. |
| `--lr RATE` | Run | `0.001` | Positive initial learning rate for Adam. |
| `--device NAME` | Run | `cpu` | Choose `cpu`, `cuda` for a supported NVIDIA GPU or `mps` for a supported Mac. |

Use the [analysis commands and options](docs/statistics.md#analysis-options) for checkpoint replay, paired comparisons, seed variation and split sensitivity.

## Experiment design

[Data preparation](nepsent/data.py) creates one shared split. The grouped protocol holds out 20% of distinct texts for testing and reserves 10% of the remaining groups for validation. The [training code](nepsent/benchmark.py) projects each frozen sentence vector to 128 features with ReLU and dropout of 0.3. The MLP then predicts a single logit. The residual head adds a two-layer skip block. The Transformer uses a single four-head encoder layer with a feed-forward width of 256 and a sequence length of one. Its attention cannot compare individual words.

The heads use Adam and binary cross-entropy with logits. Validation loss selects checkpoints, controls learning-rate reduction with patience 3 and triggers early stopping after 5 epochs without improvement. The test partition is scored after restoring the best validation checkpoint. See [the tests](tests/test_nepsent.py) for the checks on alignment, splits and metrics.

## Sources and provenance

- [NCCI 2025 archive](https://ncci.ku.edu.np/archive/2025) and [paper PDF](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf) supply the study design and published results. The archive lists the paper under NCCI 2025. The PDF header reads December 2024. The citation below follows the conference archive.
- [Samir Wagle’s Kaggle dataset](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset) supplies the versioned text, labels and frozen embeddings.
- [NepSent notebook](https://www.kaggle.com/code/abiraladhikari/nepsent) · [Kaggle editor](https://www.kaggle.com/code/abiraladhikari/nepsent/edit) · [original GitHub project](https://github.com/abiral-adhikari/NepSent). The originals may require access. The [source history](notebooks/archive/README.md) documents the imported code and its dates. The [archived Kaggle notebook](notebooks/archive/nepsent-kaggle.ipynb) and [early embedding script](notebooks/archive/original_embeddings.py) are public here. For the binary comparison, use the [current notebook](notebooks/NepSent.ipynb) or the commands above.
- [Tri-Yantra Technologies](https://github.com/Tri-Yantra-Technologies) maintains this implementation.

## Citation

If you use the benchmark, cite the study. If you use the dataset, cite the Kaggle release and describe your filtering and split. For results generated with this code, record the Git commit and the run manifest as well.

**Study** · Abiral Adhikari, Samir Wagle, Reewaj Khanal and Prashant Manandhar. [Evaluating Sentence Embedding Models for Nepali Sentiment Analysis: A Comparative Study](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf). National Conference on Computer Innovations, Kathmandu University, 2025.

**Dataset** · Samir Wagle. [Sentiment Analysis Nepali Dataset, version 5](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset/versions/5). Kaggle, 2025.

[Download both BibTeX entries](citations.bib) · [GitHub citation metadata](CITATION.cff)

The [Apache 2.0 license](LICENSE) covers the code. Kaggle lists the dataset under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Review the [dataset card](docs/dataset.md) before using the social-media text.
