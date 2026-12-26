# NepSent contributor guide

[Team and credit](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/CONTRIBUTORS.md) · [Repository](https://github.com/Tri-Yantra-Technologies/NepSent) · [Setup](#setup) · [Data files](#data-files) · [Send a pull request](#send-a-pull-request)

Start with the [public repository](https://github.com/Tri-Yantra-Technologies/NepSent). Everyone can clone it, test the code, prepare the dataset and train classifiers without access to the original Kaggle account or a private GitHub repository. A GitHub account is needed to propose changes.

## Choose your first task

| Contributor | Start here | What to open first | Required locally |
|---|---|---|---|
| [Abiral Adhikari](#abiral-adhikari) | A01–A20 · review results | [Training and checkpoints](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/benchmark.py#L61-L94) | Prepared split and one local checkpoint |
| [Samir Wagle](#samir-wagle) | S01 · audit class codes | [Source CSV reader](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L68-L86) | Source CSV only |
| [Reewaj Khanal](#reewaj-khanal) | R01 · inventory embeddings | [Matrix names and sizes](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L15-L33) | Four embedding files, no training |
| [Prashant Manandhar](#prashant-manandhar) | P01 · parse both results tables | [Published CSV](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/paper-table-2.csv) and [rerun CSV](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/grouped-seed42.csv) | A clone is enough |

The benchmark and statistical report are available. The three follow-up workstreams can start independently. The commands under **First check** run against the existing code. Files marked **Create** are the contributor’s deliverables.

## Sources

| Resource | How to use it |
|---|---|
| [NCCI 2025 archive](https://ncci.ku.edu.np/archive/2025) · [paper PDF](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf) · [Table 2](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf#page=3) | Use Table 2 for cited scores. BGE-M3 with the MLP reached 82.49% in the paper. |
| [TYT organization](https://github.com/Tri-Yantra-Technologies) · [current README](https://github.com/Tri-Yantra-Technologies/NepSent#readme) · [benchmark revision](https://github.com/Tri-Yantra-Technologies/NepSent/tree/d68c837dacbb93d5c86a8fe644007da871c323b8) · [CLI flags](https://github.com/Tri-Yantra-Technologies/NepSent#command-line-reference) | Develop on current `main`. The fixed revision identifies the original implementation of this repository’s benchmark. |
| [Kaggle listing](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset?select=final_preprocessed.csv) · [version 5](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset/versions/5) · [dataset card](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/docs/dataset.md) | Use the versioned files below. The listing credits Samir Wagle and specifies CC BY-NC 4.0. |
| [Runnable binary notebook](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/notebooks/NepSent.ipynb) · [download notebook](https://raw.githubusercontent.com/Tri-Yantra-Technologies/NepSent/main/notebooks/NepSent.ipynb) | Run locally with the project environment or import the notebook into Kaggle. The default is a one-epoch check. |
| [Published scores](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/paper-table-2.csv) · [grouped scores](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/grouped-seed42.csv) · [reference manifest](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/grouped-seed42.json) | The grouped benchmark uses a new split and corrected array alignment. Keep these measurements separate from the paper. |
| [BibTeX for both sources](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/citations.bib) · [CITATION.cff](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/CITATION.cff) · [code license](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/LICENSE) | Cite the paper for the method and the versioned dataset for the data. State the split, seed and Git revision when reporting new results. |

### Original development material

| Original link, access may be restricted | Public copy | Scope |
|---|---|---|
| [Kaggle notebook](https://www.kaggle.com/code/abiraladhikari/nepsent) · [editor](https://www.kaggle.com/code/abiraladhikari/nepsent/edit) | [Archived notebook](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/notebooks/archive/nepsent-kaggle.ipynb) · [download](https://raw.githubusercontent.com/Tri-Yantra-Technologies/NepSent/main/notebooks/archive/nepsent-kaggle.ipynb) | Earlier three-class Keras experiments. The historical truncation code can misalign rows. Use the binary notebook above for the current study. |
| [Original GitHub repository](https://github.com/abiral-adhikari/NepSent) | [Original embedding script](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/notebooks/archive/original_embeddings.py) | Early feature generation used a different model list. For the comparison, use the four pinned matrices below. |

If either original link shows a sign-in screen or 404, use the corresponding public copy. The active [data loader](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py), [classifier implementation](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/benchmark.py), [command definitions](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/__main__.py) and [tests](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/tests/test_nepsent.py) are all public.

## Setup

Use [Python 3.11](https://www.python.org/downloads/), Git and Bash on macOS, Linux or Windows through WSL. Commands assume the repository root after cloning. [GitHub CLI](https://cli.github.com/) is optional.

```bash
git clone https://github.com/Tri-Yantra-Technologies/NepSent.git
cd NepSent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python -m nepsent --help
```

The offline tests cover data, training, evaluation and aggregate results. Expect `OK`. In a new terminal, return to `NepSent` and run `source .venv/bin/activate`. For data preparation alone, [requirements-data.txt](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/requirements-data.txt) is enough. Use the [full dependencies](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/requirements.txt) for the tests and training.

### Optional notebook setup

```bash
python -m pip install "jupyterlab>=4,<5" ipykernel==6.30.1 ipython==8.37.0
python -m jupyterlab notebooks/NepSent.ipynb
```

Select the Python kernel from this virtual environment. In Kaggle, attach [version 5](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset/versions/5) and enable internet for the initial checkout, or open the notebook inside an existing checkout. Leave `FULL = False` for a smoke test. Set it to `True` for the 12-pair grid.

## Data files

The preparation command downloads the CSV. The training command downloads the selected matrix on demand. Both check the file hashes. Samir can start after preparing the CSV. Prashant can start without any downloads after installation.

```bash
python -m nepsent prepare --split grouped --seed 42
```

Expect `data/binary/samples.csv` and `data/binary/manifest.json`. There are 68,094 binary rows, with 49,031 training, 5,451 validation and 13,612 test examples. Verify the manifest before reporting results.

```bash
python - <<'PY'
import json
from pathlib import Path
from nepsent.data import read_prepared

ids, labels, parts, manifest = read_prepared(Path("data/binary"))
expected = json.loads(Path("results/grouped-seed42.json").read_text())["data"]
assert manifest == expected
assert len(ids) == len(labels) == 68094
print({name: len(indices) for name, indices in parts.items()})
PY
```

For manual downloads, save the five files below under `data/kaggle/` using the exact names shown. If a download arrives as a ZIP, extract the named file. The total is about 1.4 GB. The [checksums in the loader](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L15-L33) apply to the extracted files.

| Kaggle v5 download | Contents |
|---|---|
| [final_preprocessed.csv](https://www.kaggle.com/api/v1/datasets/download/sameerwagle/sentimentanalysisnepalidataset/final_preprocessed.csv?datasetVersionNumber=5) | 102,141 records with the original sentiment codes |
| [emb_bge_m3.npy](https://www.kaggle.com/api/v1/datasets/download/sameerwagle/sentimentanalysisnepalidataset/emb_bge_m3.npy?datasetVersionNumber=5) | BGE-M3 · 102,141 × 1,024 |
| [emb_labse.npy](https://www.kaggle.com/api/v1/datasets/download/sameerwagle/sentimentanalysisnepalidataset/emb_labse.npy?datasetVersionNumber=5) | LaBSE · 102,140 × 768 |
| [emb_e5_base.npy](https://www.kaggle.com/api/v1/datasets/download/sameerwagle/sentimentanalysisnepalidataset/emb_e5_base.npy?datasetVersionNumber=5) | mE5-base · 102,141 × 768 |
| [emb_distiluse.npy](https://www.kaggle.com/api/v1/datasets/download/sameerwagle/sentimentanalysisnepalidataset/emb_distiluse.npy?datasetVersionNumber=5) | DistilUSE · 102,140 × 512 |

If you already have the files elsewhere, pass `--source /path/to/files --offline` to both commands. The prepared dataset and each run need new output directories. If `data/binary` already exists, verify it above and reuse it. For a new split, use a different `--dataset` path for preparation and training.

## Run the experiments

**One local checkpoint** for A07 or a quick end-to-end check. This reads the full grouped dataset and trains one epoch.

```bash
python -m nepsent run --embedding bge_m3 --head mlp --epochs 1 --out runs/smoke
```

**Full grouped comparison** for A09 and P19. Run this once per checkout when needed. If the output directory exists, use a new path and update the commands that read it.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
python -m nepsent run --embedding all --head all --device cpu \
  --epochs 30 --batch-size 64 --lr 0.001 --seed 42 --out runs/comparison
```

Expect `run.json`, `results.csv`, twelve `<embedding>-<head>.pt` checkpoints and twelve matching JSON learning histories. Use the files you generated locally. Checkpoints are excluded from Git. Validate your grid with the [result table check](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/tests/test_nepsent.py#L88) and the example below.

```bash
python - <<'PY'
from pathlib import Path
from itertools import product
import csv, json

root = Path("runs/comparison")
run = json.loads((root / "run.json").read_text())
with (root / "results.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))
pairs = {(r["embedding"], r["head"]) for r in rows}
assert len(rows) == 12 and pairs == set(product(run["embeddings"], run["heads"]))
for embedding, head in pairs:
    assert all((root / f"{embedding}-{head}.{ext}").is_file() for ext in ("pt", "json"))
print("Verified 12 classifier runs")
PY
```

**Row-based sensitivity check** for S09 and A18. S09 only needs the first command. Use this alternative split for sensitivity analysis, since identical texts may cross partitions.

```bash
python -m nepsent prepare --split row --seed 42 --dataset data/row
python -m nepsent run --dataset data/row --embedding all --head all --out runs/row
```

## Shared contracts

- `row_id` is the zero-based source data row excluding the header. Raw `-1` maps to binary `0`, raw `1` maps to `1`, and raw `0` is excluded. The alternate `final_preprocessed_012.csv` is incompatible.
- `read_prepared(Path("data/binary"))` returns source IDs, binary labels, split indices and the manifest. Split indices refer to positions in the prepared table. Use `ids[parts["test"]]` to obtain the original test IDs.
- `features(source, name, ids, offline)` returns a float32 matrix in prepared order. For LaBSE and DistilUSE, the loader corrects for the missing neutral row at source ID 46,582. Apply the offset only once.
- Join predictions by `row_id` within a matching `samples_sha256` and split. Include training seed, embedding and head as run identifiers. Select thresholds and hyperparameters using validation only. Keep test labels out of all selection code.
- Only share aggregate metrics. Keep posts, row-level predictions, checkpoints, vectors, credentials and local run logs under ignored paths. Review [the ignore rules](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/.gitignore). Files under `results/` may be tracked, including CSVs.
- New modules, tests and output paths are proposals below. Put CLI parsing in each new module, reuse the existing functions and document `--help`. Keep the published and seed-42 reference tables unchanged.

## Abiral Adhikari

**Benchmark and analysis delivered.** [Statistical report](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/docs/statistics.md) · [experiment index](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/docs/statistics.md#experiment-index) · [analysis flags](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/docs/statistics.md#analysis-options)

**First check** after the [one-epoch run](#run-the-experiments). This verifies the checkpoint, computes test predictions and checks the scores against the training record.

```bash
python -m nepsent.evaluate --run runs/smoke --split test --out runs/smoke-replay
```

For a full comparison, follow the [reproduction commands](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/docs/statistics.md#reproduce-the-analysis). The [evaluator](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/nepsent/evaluate.py) writes local row-level files. Keep them under `runs/`. The [paired comparisons](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/nepsent/uncertainty.py) and [seed summary](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/nepsent/experiments.py) publish aggregate results. Future independent audits can use [the grouping helper](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/nepsent/data.py) and the [reference confusion counts](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/results/grouped-seed42.csv).

| ID | Change | Evidence or acceptance check |
|---|---|---|
| A01 | Prepare v5 data and align vectors | [Completed b9a1be2](https://github.com/Tri-Yantra-Technologies/NepSent/commit/b9a1be23623f0486b7475352cf39720e3ab5deaf) |
| A02 | Implement training and validation-based selection | [Completed e77a9dd](https://github.com/Tri-Yantra-Technologies/NepSent/commit/e77a9ddd1edaa4a771f19d5ac549c2a784568608) |
| A03 | Separate reported and rerun scores with tests | [Completed f8b846d](https://github.com/Tri-Yantra-Technologies/NepSent/commit/f8b846d80524c9995f8a7083d8bd38931c8dc879) |
| A04 | Add paper and dataset citation metadata | [Completed 2f90597](https://github.com/Tri-Yantra-Technologies/NepSent/commit/2f90597784453b139fd6da68810de6ed99cdd90f) |
| A05 | Publish the reproduction and reuse guide | [Completed f9db1ec](https://github.com/Tri-Yantra-Technologies/NepSent/commit/f9db1ec45741e64d18a1b61442ebd83b4207d8b6) |
| A06 | Validate the Kaggle reference against CFF 1.2 | [Completed d68c837](https://github.com/Tri-Yantra-Technologies/NepSent/commit/d68c837dacbb93d5c86a8fe644007da871c323b8) |
| A07 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/d37fc90823733264886ccc2660fb7a88f28ebe54) · Restore saved heads against a verified dataset | Infer width and head from the run record. Test a CPU round trip and reject mismatched weights or sample hashes before inference. |
| A08 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/1ae64a5e299e7063beb6475f9008cb6eb9ae8a61) · Export local validation probabilities | Save only row ID, label, probability and run keys. Confirm unique IDs, finite values and no test rows. |
| A09 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/1ae64a5e299e7063beb6475f9008cb6eb9ae8a61) · Evaluate saved checkpoints on the untouched test set | Recompute all 12 confusion matrices. Compare with the recorded metrics to rounding tolerance. |
| A10 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/179099cab03c0d085f88161c063515241bee36f8) · Join two predictions by sample identity | Shuffled inputs give identical pairs. Missing rows, duplicate IDs or divergent labels must fail. |
| A11 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/ac4b346d05f7d815a3be3cfb0dd7d073da442ef3) · Implement paired bootstrap intervals for accuracy differences | Resample matched examples together. Identical predictions give a zero-width interval at zero. |
| A12 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/bb98a491a6916975a2246a02c67172ced7771a69) · Bootstrap repeated comments as groups | Use the exact-text definition shared with S05. Check every copy of a repeated text moves together. |
| A13 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/1369dee1c79fb62e42470442b2d7c65b93731906) · Estimate macro-F1 differences under resampling | Check a hand-computed fixture including a resample with a missing class. Keep class order fixed. |
| A14 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/dc073cf0f4e7a59456aad348b9ce8621a39332ee) · Implement an exact paired disagreement test | Confirm the two-sided result on a known discordance table and the all-agree case. |
| A15 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/dc073cf0f4e7a59456aad348b9ce8621a39332ee) · Adjust for multiple comparisons | Define the baseline comparisons in advance and test Holm adjustment on tied p-values. |
| A16 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/d4ab51339acdf3c17ebb169d02d0f0adaff6f674) · Add a multi-seed runner with a fixed data split | Use training seeds 42, 43 and 44 on one manifest. Ensure every run gets a unique output path. |
| A17 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/c152921510ccf2ec5a5957fe414e603d047bbd2a) · Summarize seed variation separately from sampling uncertainty | Reject mixed sample hashes. Report mean, sample standard deviation and seed count per pair. |
| A18 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/9ae8957d57c6a566f32eb80a971360a75114cba2) · Measure sensitivity to split choice | Compare grouped and stratified rows with fixed training settings. Report pairwise overlap counts for S09 review and avoid paired testing across different test sets. |
| A19 | [Statistical comparison report](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/docs/statistics.md) | Includes interval definitions, exact sample sizes and the BGE-M3 classifier gap. Link P06–P09 figures when available. |
| A20 | [Experiment index](https://github.com/Tri-Yantra-Technologies/NepSent/blob/main/docs/statistics.md#experiment-index) | Includes current commands, results, manifests and code revisions. P19 remains an independent check. |

## Samir Wagle

**Start at S01.** Create `nepsent/audit.py`, `nepsent/export.py`, `tests/test_audit.py` and `docs/data-audit.md`. Work on `samir/data-audit`. Prashant reviews public artifacts. Read the [label conversion](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L68-L86), [split functions](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L87-L126) and [dataset counts](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/docs/dataset.md#counts-and-label-mapping).

**First check** after preparation. The input keeps the neutral class. Audit it before filtering.

```bash
python - <<'PY'
import csv
from collections import Counter
from pathlib import Path

with Path("data/kaggle/final_preprocessed.csv").open(encoding="utf-8-sig", newline="") as f:
    counts = Counter(row["sentiment"] for row in csv.DictReader(f))
assert counts == {"-1": 34047, "0": 34047, "1": 34047}
print(counts)
PY
```

**Delivery sequence** · S01–S04 validate the raw data. S05–S11 define duplicate groups and audit both splits. For S05, share a deterministic mapping from `row_id` to a group ID based on the exact UTF-8 text. Use a stable digest rather than the process-specific Python `hash()`. Keep the mapping local. S12–S16 add exports without modifying the reference dataset. S17–S20 publish aggregate results and a reproducible text baseline.

Proposed entry point after S17 is `python -m nepsent.audit --source data/kaggle --dataset data/binary --out runs/audit`. Include `counts`, `distinct_texts`, `conflicting_groups` and pairwise split overlaps in `runs/audit/summary.json`. Share the schema with Abiral and Prashant.

| ID | Proposed commit | Acceptance check |
|---|---|---|
| S01 | Audit the original Kaggle class codes before filtering | Count exactly 34,047 per source class. Reject the alternate 0/1/2 label file. |
| S02 | Diagnose schema and row errors with safe messages | Detect missing columns, duplicate headers and ragged lines. Report positions without comment text. |
| S03 | Profile missing and sentinel text values | Distinguish blank cells from literal `nan` and identify the neutral position 46,582. |
| S04 | Reconcile raw and distinct-text counts | Confirm 102,141 source rows, 101,996 distinct strings and 68,094 binary rows on v5. |
| S05 | Build stable duplicate groups | Assign deterministic local group IDs to identical texts. Equal strings join regardless of row order. Share the interface with Abiral. |
| S06 | Audit contradictory labels within duplicates | Report the five mixed-polarity groups without exposing text or individual identifiers. |
| S07 | Measure Unicode normalization sensitivity | Compare exact and NFC distinct counts on a synthetic Devanagari fixture and v5. Keep the original text unchanged. |
| S08 | Profile length by split and class | Export percentiles and predefined length bins. Check short and empty fixtures and totals. |
| S09 | Audit cross-split duplicate leakage | Count shared groups for all three split pairs in grouped and row modes. The grouped result must be zero. |
| S10 | Reconstruct the source mapping for each sample | Verify binary labels against original source IDs. Intentionally swap two rows and detect the mismatch. |
| S11 | Validate split manifests against the CSV | Catch unknown partitions, mismatched class totals and modified seeds with a regenerated split. |
| S12 | Add a per-split export for downstream trainers | Create three UTF-8 CSVs without overwriting existing files. Their union must recover the input by ID. |
| S13 | Support streaming JSON Lines export | Round-trip commas, quotes, line breaks and Nepali characters with standard JSON. |
| S14 | Add a documented data schema for consumers | Specify label codes, row ID type and allowed split names. Validate positive and invalid fixtures. |
| S15 | Export a local conflict-exclusion variant | Remove complete conflicting groups and record exclusions in a new manifest. Keep the baseline intact. |
| S16 | Export a local one-row-per-text variant | Use a declared rule for representative selection after S15. Verify uniqueness and report class changes. |
| S17 | Generate a data-only audit summary | Produce aggregate JSON with schema version, counts, checksums and overlap. Test for absence of raw text. |
| S18 | Add an independent dataset-use example | Train a character n-gram baseline on training rows, validate settings on validation data and report once on test. |
| S19 | Document derived data and attribution | Give examples of citing the source version and disclosing filters. Link the original terms without changing them. |
| S20 | Publish an aggregate v5 audit report | Rebuild S17 from a clean cache. Include S08 and S09 tables and link S18 with its protocol. |

## Reewaj Khanal

**Start at R01.** Create `nepsent/diagnostics.py`, `nepsent/probes.py`, `tests/test_diagnostics.py` and `docs/embeddings.md`. Work on `reewaj/embedding-checks`. Samir reviews row identity and Abiral reviews controlled comparisons. Read the [checksum and download code](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L36-L67), [offset correction](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/nepsent/data.py#L143-L158) and [alignment fixture](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/tests/test_nepsent.py#L20-L26).

**First check** downloads or reuses the four matrices and reads only their headers after verifying each checksum. It does not train classifiers.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from nepsent.data import EMBEDDINGS, source_file

for name, (filename, rows, width) in EMBEDDINGS.items():
    path = source_file(Path("data/kaggle"), filename, offline=False)
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    assert matrix.shape == (rows, width) and matrix.dtype == np.float32
    print(name, matrix.shape, matrix.dtype)
PY
```

**Delivery sequence** · R01–R05 validate matrix integrity and offsets. R06–R09 profile the training partition. R10–R16 add controlled probes. Fit transformations on training rows and choose settings on validation rows. R17–R20 report compute costs and reproducibility limits. Coordinate with Samir before sharing any repeated-text statistics.

Proposed entry point after R05 is `python -m nepsent.diagnostics --source data/kaggle --dataset data/binary --out runs/diagnostics`. Save matrix names, counts, dimensions, norms and alignment checks in `runs/diagnostics/summary.json`. Match filenames to the pinned matrix inventory. The historical E5-large generator cannot identify the exact revision of the mE5-base matrix.

| ID | Proposed commit | Acceptance check |
|---|---|---|
| R01 | Inventory the four frozen matrices | Report filename, expected hash, dimensions, rows and dtype for each v5 file. |
| R02 | Add a streaming finite-value scan | Bound memory by chunk size. Detect a synthetic NaN and infinity with their matrix row numbers. |
| R03 | Check duplicate-text vectors on both sides of the missing row | Verify cross-boundary pairs such as source IDs 3439 and 82666. Test both short and full matrices. |
| R04 | Demonstrate the effect of a one-row alignment error | On a local diagnostic fixture compare correct offsets and naive truncation. Never change benchmark labels. |
| R05 | Profile vector norms by embedding | Record minimum, median, maximum and zero-vector count. Test a known unit-vector fixture. |
| R06 | Find collapsed feature dimensions | Report zero-variance columns on training data only. Test one constant column. |
| R07 | Estimate average pairwise cosine similarity | Sample unique training pairs with a seed, excluding equal texts. Check bounded values and repeatability. |
| R08 | Measure neighborhood agreement across embeddings | Use the same training examples across matrices. Exclude self-matches and repeated text. Test identical vectors. |
| R09 | Compute class centroid separation | Fit on training features only. Check a synthetic case with orthogonal class means. |
| R10 | Add a nearest-centroid baseline | Predict validation labels using training centroids. Reuse common metric definitions. |
| R11 | Add a regularized linear probe | Fit logistic regression on frozen training vectors. Test separable and constant fixtures. |
| R12 | Select probe strength on validation data | Compare a fixed grid. Keep test IDs inaccessible to the selection routine. |
| R13 | Evaluate four frozen linear probes | Use the same manifest for all four. Store aggregate scores and the selected settings. |
| R14 | Quantify feature dimensionality with PCA | Fit on training rows, report variance at 64, 128 and 256 dimensions. Test rank-deficient inputs. |
| R15 | Compare linear probes at a common dimension | Apply training-fitted projections to validation and test features. Keep the full-width baseline separate. |
| R16 | Add a controlled normalization ablation | Compare stored vectors with explicitly normalized copies. Guard against division by zero and preserve memory-mapped inputs. |
| R17 | Benchmark feature loading costs | Measure warm-cache time and peak memory by file. Record hardware, software and repeat count. |
| R18 | Measure head parameter counts by embedding | Derive values from the actual modules. Cross-check one MLP analytically. |
| R19 | Document embedding provenance and remaining unknowns | Separate verified array filenames and offsets from unverified tokenizer, pooling and model-revision assumptions. |
| R20 | Publish the embedding diagnostics report | Summarize R03, R05, R13, R15 and R17 with aggregate tables and commands. Request a second-person rerun. |

## Prashant Manandhar

**Start at P01.** Create `nepsent/report.py`, `tests/test_report.py`, `docs/reports/` and later `.github/workflows/`. Work on `prashant/results-viewer`. Reewaj reviews schema handling and figures. Use [Table 2](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/paper-table-2.csv), [grouped metrics](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/grouped-seed42.csv), [run metadata](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/results/grouped-seed42.json) and the [existing integrity test](https://github.com/Tri-Yantra-Technologies/NepSent/blob/d68c837dacbb93d5c86a8fe644007da871c323b8/tests/test_nepsent.py#L88).

**First check** uses only the standard library and the checked-in CSVs. The two files order precision and recall differently. Read columns by name.

```bash
python - <<'PY'
import csv
from pathlib import Path

for name in ("paper-table-2", "grouped-seed42"):
    with Path(f"results/{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r["embedding"], r["head"]) for r in rows}) == 12
    best = max(rows, key=lambda r: float(r["accuracy_pct"]))
    print(name, best["embedding"], best["head"], round(float(best["accuracy_pct"]), 2))
PY
```

Expected leaders are `bge_m3 mlp 82.49` for the study and `bge_m3 transformer 88.47` for the grouped benchmark. Only the new results have confusion counts.

**Delivery sequence** · P01–P05 validate tables and show the two sources separately. P06–P09 produce accessible figures from aggregates. P10–P14 add run histories and a local report. Generate the one-epoch run for a history fixture. P15–P18 add CI checks. P19–P20 use an independent full run to verify and publish the report.

Proposed entry point after P04 is `python -m nepsent.report --paper results/paper-table-2.csv --metrics results/grouped-seed42.csv --out runs/report`. The reader must accept a partial grid and label it clearly. For workflow changes, have a maintainer review the YAML and run it without repository secrets.

| ID | Proposed commit | Acceptance check |
|---|---|---|
| P01 | Read published and computed result schemas | Parse columns by name. Preserve their different precision and recall ordering. |
| P02 | Validate the experiment grid | Detect a missing pair, duplicates, unexpected IDs and partial runs. Mark partial runs clearly. |
| P03 | Verify metrics from confusion counts | Recompute per-class scores, accuracy and macro-F1. Detect swapped positive and negative fields. |
| P04 | Render a Markdown accuracy table | Build the four-by-three table from each source and compare with the README. |
| P05 | Add separate class-level tables | Display positive and negative precision, recall and F1 with explicit units. Test missing fields. |
| P06 | Render static accuracy heatmaps | Include visible numbers, a shared scale and a descriptive caption for each source. |
| P07 | Plot within-embedding variation | Show the range over three heads in percentage points. Verify the published BGE-M3 gap is 1.24. |
| P08 | Plot within-head variation | Show the range across embeddings. Check the published MLP gap is 11.66 points. |
| P09 | Add confusion matrix views for fresh runs | Include raw counts, row percentages and a fixed negative-first label order. Handle zero support. |
| P10 | Render validation learning curves | Read per-epoch JSON and mark the actual best epoch. Test an early-stopped fixture. |
| P11 | Surface run provenance alongside each report | Include split, seed, software versions and sample checksum. Never infer missing provenance for the paper table. |
| P12 | Add a summary of missing or incomplete artifacts | Signal a missing checkpoint or history separately from missing metric rows. |
| P13 | Build a local report page for both result sources | Use distinct sections, accessible tables and relative links. Check it without a web server. |
| P14 | Add keyboard-accessible result navigation | Verify focus order and readable content without scripts or color cues. |
| P15 | Add a clean Python 3.11 CPU test workflow | Run the offline unit tests on pull requests without private credentials or large downloads. |
| P16 | Check README options against CLI help | Fail a fixture when a flag is renamed or disappears. Check both subcommands. |
| P17 | Validate the two citation records in CI | Check CFF schema, author order, BibTeX keys and source URLs. Keep tool dependencies separate. |
| P18 | Guard against accidental publication of local data | Test staged file paths for raw CSVs, feature arrays, checkpoints and secret files. Allow only reviewed aggregate tables. |
| P19 | Independently reproduce the seed-42 comparison | Start from a fresh clone. Record actual environment and compare 12 pairs within a stated numeric tolerance. |
| P20 | Publish the verification report | Link the independent run, checksums, comparison tables and accessible figures. Label any unresolved differences. |

## Dependencies and review

| When | What to exchange | Who can proceed |
|---|---|---|
| S05 | Local grouping function, a synthetic fixture and its behavior on reordered rows | Compare against the grouping helper used in A12. Reewaj can reuse the same rule. |
| S09 | Pairwise overlap counts for the grouped and stratified splits | Independently check the three overlap counts in A18 for both splits. |
| A09 | [Code](https://github.com/Tri-Yantra-Technologies/NepSent/commit/1ae64a5e299e7063beb6475f9008cb6eb9ae8a61) · Confusion counts, split hash and a sample aggregate record | Prashant can verify P03 and P09 against an independent run. |
| R03 and R13 | Alignment evidence and probe metrics with the same split hash | Abiral can distinguish feature alignment from classifier effects. |
| P06–P09 and P19 | Figure links and independent measurement notes | Link the reviewed figures and independent results from the experiment index. |

## Send a pull request

The commands below assume `origin` points to [TYT NepSent](https://github.com/Tri-Yantra-Technologies/NepSent). Sign in to your own GitHub account. Set a Git name and a verified email or GitHub-provided no-reply address before committing. If you have a [pending invitation](https://github.com/Tri-Yantra-Technologies/NepSent/invitations), accept it with the invited account. If you cannot push directly, [create a fork](https://github.com/Tri-Yantra-Technologies/NepSent/fork) and follow the fork steps below. Reading and running the code does not require write access.

### 1. Create a branch

Use your branch name from the workstream above. This example uses Samir’s first batch. For later batches choose a fresh name.

```bash
git remote -v
git config --get user.name
git config --get user.email
git switch main
git pull --ff-only origin main
git switch -c samir/data-audit
```

### 2. Implement and check the change

Each row proposes a reviewable outcome. Include tests and a short usage note with the implementation. Test missing input, invalid data and the expected result. The following example assumes you have created the S01 files. Substitute your own paths and commit subject.

```bash
python -m unittest discover -s tests -v
git status --short
git add nepsent/audit.py tests/test_audit.py
git diff --cached --stat
git diff --cached --check
git commit -m "Audit the original Kaggle class codes before filtering"
```

### 3. Push using one route

**Direct access** · Run these after implementing a batch. If you prefer the web interface, push first and [compare your branch against main](https://github.com/Tri-Yantra-Technologies/NepSent/compare).

```bash
git push -u origin HEAD
gh pr create --repo Tri-Yantra-Technologies/NepSent --base main --head "$(git branch --show-current)" --fill
```

**Fork access** · Keep the TYT remote as `origin`. After creating the fork under your username, add it once as `fork`. These commands assume [GitHub CLI](https://cli.github.com/) is signed in and your fork is named `NepSent`. If you already added the fork remote, skip the `git remote add` line.

```bash
me=$(gh api user --jq .login)
git remote add fork "https://github.com/$me/NepSent.git"
git push -u fork HEAD
gh pr create --repo Tri-Yantra-Technologies/NepSent --base main --head "$me:$(git branch --show-current)" --fill
```

Without GitHub CLI, add the fork’s HTTPS URL as the `fork` remote and push to it. Open [Compare](https://github.com/Tri-Yantra-Technologies/NepSent/compare), select **compare across forks**, choose your fork and branch as the head and `Tri-Yantra-Technologies/NepSent:main` as the base.

### 4. Review and merge

Link your [pull request](https://github.com/Tri-Yantra-Technologies/NepSent/pulls) to the task IDs. Include the command, environment, input checksum, outcome, limitations and relevant tests. Check the staged files for sensitive data. Ask the named reviewer to run the acceptance check. Where individual commits need to remain visible, use a merge commit instead of squashing. Mark tasks complete after the changes are merged.

## Troubleshooting

| Symptom | Next step |
|---|---|
| Private project or editor gives 404 | Use the [public notebook and source copies](#original-development-material). |
| `No module named nepsent` | Start in the directory containing `nepsent/` and activate `.venv`. |
| Missing Kaggle file or checksum failure | Confirm [v5](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset/versions/5), exact filenames and raw file types. A saved sign-in page is not a CSV or an array. Use a fresh `--source` directory. |
| Directory exists | Reuse the prepared dataset or choose a fresh `--dataset` or `--out`. Avoid deleting a teammate's run. |
| Missing checkpoint | Run the [one-epoch check](#run-the-experiments). The repository includes scores, not trained weights. |
| Insufficient memory | Use one embedding and one head at a time with a smaller `--batch-size` and a separate output path for each pair. |
| Push rejected | Confirm the signed-in account and destination with `gh auth status` and `git remote -v`. Use the fork route if necessary. |
