# NepSent dataset card

[Prepare the data](../README.md#prepare-the-dataset) · [Kaggle v5](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset/versions/5) · [Paper, Sections 3.1–3.3](https://ncci.ku.edu.np/uploads/archive/1770519872205-KUSET_Evaluating_Sentence_Embedding_Models_for_Nepali_Sentiment_Analysis__A_Comparative_Study-Adam-First-man.pdf#page=2) · [Citations](../citations.bib)

## What one record means

One row represents a preprocessed Nepali social-media post. The task is to predict positive or negative sentiment from the text. The paper describes general comments, election tweets and COVID-19 tweets. The authors used OpenAI o3 to assign sentiment and manually inspected a sample. Ambiguity between positive and neutral labels motivated the binary task. Labels can be wrong, especially for sarcasm and mixed sentiment.

| Column in `samples.csv` | Meaning |
|---|---|
| `row_id` | Zero-based data row in the original CSV, excluding the header. Keep this ID when selecting embeddings. |
| `text` | The original `preprocessed` string. No additional normalization is applied. |
| `label` | Integer `0` for negative, `1` for positive. |
| `split` | `train`, `validation` or `test`. Select checkpoints on validation data and evaluate on test data. |

## Counts and label mapping

The [source file](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset?select=final_preprocessed.csv) includes `cleaned_tweet`, `sentiment` and `preprocessed`. Its labels are `-1` negative, `0` neutral and `1` positive. The alternate `final_preprocessed_012.csv` uses different codes and is incompatible with this loader.

| Source or selection | Count |
|---|---:|
| Kaggle v5 data rows | 102,141 |
| Rows per source class | 34,047 |
| Distinct strings in `preprocessed`, counting the literal `nan` | 101,996 |
| Binary rows after excluding neutral | 68,094 |
| Distinct binary texts | 68,019 |
| Distinct binary texts with both labels | 5 |

The paper states 101,996 comments. That number matches the distinct string count in this file. The authors’ exact counting procedure is unknown. The export keeps every positive and negative row, including repeats, to preserve the published class counts. Grouping prevents the same string from appearing on both sides of a split. Similar wording, shared authors and quoted content can still overlap.

### Default split

`GroupShuffleSplit` reserves 20% of the distinct texts for testing, then 10% of the remaining groups for validation. The seed is 42 for each split. Counts are in rows.

| Split | Negative | Positive | Total |
|---|---:|---:|---:|
| Train | 24,361 | 24,670 | 49,031 |
| Validation | 2,746 | 2,705 | 5,451 |
| Test | 6,940 | 6,672 | 13,612 |

The optional `--split row` uses stratified random rows. Repeated text can cross partitions in that mode. Record the split name, seed and `samples_sha256` with any reported result. The [reference manifest](../results/grouped-seed42.json) identifies the released comparison.

## Frozen embedding files

| CLI name | Kaggle v5 file | Rows × features |
|---|---|---:|
| `bge_m3` | `emb_bge_m3.npy` | 102,141 × 1,024 |
| `labse` | `emb_labse.npy` | 102,140 × 768 |
| `e5_base` | `emb_e5_base.npy` | 102,141 × 768 |
| `distiluse` | `emb_distiluse.npy` | 102,140 × 512 |

Source row 46,582 is neutral and has the literal string `nan`. Two arrays omit it. For LaBSE and DistilUSE, the [loader](../nepsent/data.py) subtracts one from every later `row_id` before indexing. For BGE-M3 and mE5-base it uses the unmodified ID. The missing row itself never enters the binary task. Truncating all arrays at the end would pair many labels with the wrong text.

The release checks compared 109 duplicate-text pairs involving a later row. All four matrices matched those pairs at cosine similarity above 0.999 after alignment. Each source file is checked against a pinned SHA-256 digest. Precomputed vectors support comparisons on this dataset only. Encoding new texts requires the original encoder and preprocessing configuration.

## Terms and limitations

The [Kaggle listing](https://www.kaggle.com/datasets/sameerwagle/sentimentanalysisnepalidataset) credits Samir Wagle and specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain attribution, indicate the binary filtering and label remapping, and check the source terms before reuse. The repository’s Apache license applies to code. The text, embeddings and trained weights are downloaded or generated locally.

The source contains social-media language that may be sensitive or offensive. Avoid republishing posts or identifying their authors. A balanced binary benchmark does not estimate the prevalence of real-world sentiment. This task excludes neutral and mixed opinions.
