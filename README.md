# TCGA+GTEx AML classifier - and why its perfect score is fake

An AML vs normal-blood classifier built from TCGA acute myeloid
leukaemia and GTEx whole-blood RNA-seq - every model scores ROC-AUC
**1.0000**, and that perfect score is a **batch artefact**, not leukaemia
biology. This repo is the honest record of that: the code, the numbers,
and the test that exposes it.

The comparison with the Rahi ALL classifier lives in the Rahi repo:
[leukemia-classifier](https://github.com/0verdoz/leukemia-classifier) -
see its [COMPARISON.md](https://github.com/0verdoz/leukemia-classifier/blob/main/COMPARISON.md).
The unseen-data tests with full confusion matrices live there too:
[EXTERNAL_TESTS.md](https://github.com/0verdoz/leukemia-classifier/blob/main/EXTERNAL_TESTS.md).

## Aim - why this repo exists

The aim of the whole project is to build a leukaemia predictor that
actually predicts leukaemia. Abbasi et al. 2024 claimed to predict
leukaemia, but their data has no healthy controls at all, so their
models can only predict a specimen flag, not leukaemia. We proved
that in a clean reproduction, in its own repo:
[leukemia-reproduction](https://github.com/0verdoz/leukemia-reproduction).

So the project starts over on data that does have controls. This repo
is the AML half: it predicts Acute Myeloid Leukaemia (AML) against
normal blood. The Rahi repo predicts Acute Lymphoblastic Leukaemia
(ALL). Recall depends on the dataset - the Rahi champion catches 80%
of healthy samples, while the models here claim 100%, and that 100%
is a batch artefact. Neither dataset alone predicts leukaemia as a
whole; that would need the different leukaemia datasets combined
into one predictor, which is a separate project.

## The short version

- **Data:** 173 TCGA-LAML + 70 GTEx whole blood, 60,498 Ensembl genes,
  RNA-seq log2(TPM+0.001) via the UCSC Xena Toil recompute.
- **Result:** every model ROC-AUC 1.0000 on all 5 seeds - Random Forest,
  Gradient Boosting, logistic regression, FNN, RNN, all perfect.
- **The catch:** feed it 50 TCGA breast tumours and the Gradient
  Boosting champion calls **92% of them "leukaemia"**; feed it 50 GTEx
  muscle samples and it calls **0%** "leukaemia". It learned to tell
  the TCGA project from the GTEx project. The top genes are
  pseudogenes (RN7SL182P, SETP10, HNRNPA1P5 and friends) - features
  that track library prep and sample handling, not disease.
- **The nuance (new):** the batch failure is model-specific, not
  universal. Random Forest and logistic regression call **0 of 50**
  breast tumours leukaemia, confidently. That does not clear them -
  no test in this data can show whether they learned real biology -
  but the project-detector problem belongs to the Gradient Boosting
  model, not to every model on this data. Full numbers in
  [TCGA_DEEP_DIVE.md](TCGA_DEEP_DIVE.md).
- **Verdict:** do not serve any model from this repo as a leukaemia
  predictor. It would call a breast tumour leukaemia.

## How to run

```bash
git clone https://github.com/0verdoz/leukemia-tcga-gtex.git
cd leukemia-tcga-gtex
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# Fetch the data from UCSC Xena Toil (phenotype + expression) -
# the data itself is not in this repo
venv/bin/python src/fetch_tcga_gtex.py
venv/bin/python src/fetch_tcga_expression.py

# Train (same pipeline as the Rahi v2 runs, 5 seeds)
venv/bin/python src/train_tcga.py

# Deep dive + the cross-tissue batch test that exposes the artefact
venv/bin/python src/evaluate_tcga.py

# Confusion matrices on unseen data (held-out + cross-tissue)
venv/bin/python src/compute_confusion.py
```

Python 3.12.

## The pipeline

Same pipeline as the Rahi v2 runs, so the difference in results is
the data, not the method: KNN imputation, variance filter,
SelectKBest 200 genes, scaler, then the model (SMOTE where used,
applied to training data only). 5 seeds, stratified 80/20.

```mermaid
flowchart LR
    A[Xena Toil download] --> B[ETL align to 60,498 genes]
    B --> C[Pipeline KNN impute and select 200 genes]
    C --> D[Model RF GB LR FNN RNN]
    D --> E[Held-out test and cross-tissue test]
```

| Stage | What happens | Where |
|---|---|---|
| Extract | Fetch phenotype + expression from UCSC Xena Toil; fetch cross-tissue controls (TCGA breast, GTEx muscle) | `src/fetch_tcga_gtex.py`, `src/fetch_tcga_expression.py`, `src/fetch_cross_tissue.py` |
| Transform | Align every table to the 60,498 Ensembl genes; KNN-impute; pick the 200 most informative genes; scale | the pipeline in `src/train_tcga.py` |
| Train & evaluate | 5 seeds, stratified 80/20, metrics written as JSON; deep dive + batch test | `src/train_tcga.py`, `src/evaluate_tcga.py`, `results/*.json` |
| External test | Confusion matrices on held-out sets and on the cross-tissue set | `src/compute_confusion.py`, `results/confusion_matrices.json` |

## Models - held-out results

5-seed means. Every call at threshold 0.5. The positive class is
LAML; the negative class is GTEx whole blood.

| Model | ROC-AUC | LAML recall | GTEx recall | Accuracy |
|---|---|---|---|---|
| Random Forest, no SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest + SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Gradient Boosting, no SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Gradient Boosting + SMOTE | 0.9857 | 1.0000 | 0.9714 | 0.9918 |
| Logistic Regression, no SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Logistic Regression + SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| FNN, class weights | 1.0000 | 0.9943 | 1.0000 | 0.9959 |
| FNN + SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| RNN, class weights | 1.0000 | 0.9943 | 1.0000 | 0.9959 |
| RNN + SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

These held-out numbers mean little on their own: every LAML sample
in the test set comes from TCGA and every control comes from GTEx,
so a model that learned the project split scores perfectly here
without learning leukaemia biology. The real test is the
cross-tissue one below. Full confusion matrices (TP, FP, TN, FN)
in [EXTERNAL_TESTS.md](https://github.com/0verdoz/leukemia-classifier/blob/main/EXTERNAL_TESTS.md)
and `results/confusion_matrices.json`.

## External test - confusion matrices

50 TCGA breast tumours plus 50 GTEx skeletal-muscle samples.
Neither is LAML and neither is blood. Every sample here is NOT
LAML, so TP = 0 and FN = 0 by construction. The FP column is the
whole story: a false positive is a sample from another project
wrongly called leukaemia. Pooled over the cross-tissue set, n = 100.

| Model | FP | TN | Correct out of 100 | Accuracy | Mean P(LAML) on breast tumours |
|---|---|---|---|---|---|
| Random Forest + SMOTE | 0 | 100 | 100 | 1.0000 | 0.09 |
| Logistic Regression + SMOTE | 0 | 100 | 100 | 1.0000 | 0.01 |
| Gradient Boosting, no SMOTE | 45 | 55 | 55 | 0.5500 | 0.90 |
| Gradient Boosting + SMOTE (champion) | 46 | 54 | 54 | 0.5400 | 0.92 |

Gradient Boosting calls 46 of 50 breast tumours leukaemia, and
confidently (mean probability 0.92), while calling all 50 muscle
samples correctly - it learned "TCGA means leukaemia". Random Forest
and Logistic Regression pass the same check with 0 false positives,
confidently (mean probability 0.09 and 0.01). That splits the verdict:
the project-detector problem belongs to Gradient Boosting, not to
every model. It does not prove the other two learned real biology -
the other direction of the confound (GTEx with leukaemia, TCGA
normal blood) does not exist in this data, so it cannot be tested.
Full write-up: [TCGA_DEEP_DIVE.md](TCGA_DEEP_DIVE.md).

## No front-end - deliberate

This repo has no front-end and no serving code, on purpose. The
Rahi repo serves its champion because the Rahi signal is real. No
model in this repo has earned that: the held-out scores are perfect
because the project split is in the test set, and the one model
tested hardest against outside data fails. Until a same-project
control exists, nothing here ships as a leukaemia predictor.

## What is in here

```
leukemia-tcga-gtex/
├── README.md                  this file
├── TCGA_DEEP_DIVE.md          deep-dive findings + confusion matrices
├── requirements.txt
├── .gitignore
├── src/
│   ├── fetch_tcga_gtex.py     phenotype + sample selection (Xena Toil)
│   ├── fetch_tcga_expression.py  TPM fetch, chunked + checkpointed
│   ├── fetch_cross_tissue.py  batch-test controls (BRCA + muscle)
│   ├── train_tcga.py          TCGA v1, same pipeline as Rahi v2
│   ├── evaluate_tcga.py       TCGA deep dive + batch test
│   ├── compute_confusion.py   confusion matrices, held-out + cross-tissue
│   └── save_tcga_model.py     save the fitted model
├── data/
│   └── tcga_gtex/             expression, labels, cross-tissue controls
│                              (fetched by the scripts, not in the repo)
└── results/
    ├── tcga_v1_metrics.json   TCGA v1 numbers (5 seeds)
    ├── tcga_deepdive.json     TCGA deep dive + batch-test verdict
    ├── confusion_matrices.json  TP/FP/TN/FN, held-out + cross-tissue
    └── *_model.pkl            saved models (not in the repo)
```

## Data notes

- Source: UCSC Xena Toil recompute, cohort "TCGA TARGET GTEx",
  expression as log2(TPM+0.001). One artifact row (`sampleID`, not a
  gene) was dropped from the fetched matrix.
- The Frontiers 2023 paper this design follows used 150 AML vs 70
  controls; the current cohort has 173 LAML.
- TCGA has no normal-blood controls and GTEx has no leukaemia, so no
  same-project control exists inside this data - the confound can only
  be exposed with outside samples, which is what the batch test does.

## What would fix it

- Batch correction (e.g. ComBat) on the combined matrix, then re-test
  with the same cross-tissue check - the check, not the ROC-AUC, is the
  pass mark.
- Or a control cohort from TCGA itself - which does not exist for blood.
  The honest fix is a different dataset.

## License

The code in this repository, and any model weights released with it, are available under the MIT License (see LICENSE). The datasets are not covered by this license: TCGA and GTEx data remain under their original providers' terms.

