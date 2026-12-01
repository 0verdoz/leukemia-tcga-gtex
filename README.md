# TCGA+GTEx AML classifier — and why its perfect score is fake

An AML vs normal-blood classifier built from TCGA acute myeloid
leukaemia and GTEx whole-blood RNA-seq — every model scores ROC-AUC
**1.0000**, and that perfect score is a **batch artefact**, not leukaemia
biology. This repo is the honest record of that: the code, the numbers,
and the test that exposes it.

The comparison with the Rahi ALL classifier lives in the Rahi repo:
[leukemia-classifier](https://github.com/0verdoz/leukemia-classifier) —
see its [COMPARISON.md](https://github.com/0verdoz/leukemia-classifier/blob/main/COMPARISON.md).

## The short version

- **Data:** 173 TCGA-LAML + 70 GTEx whole blood, 60,498 Ensembl genes,
  RNA-seq log2(TPM+0.001) via the UCSC Xena Toil recompute.
- **Result:** every model ROC-AUC 1.0000 on all 5 seeds — Random Forest,
  Gradient Boosting, logistic regression, FNN, RNN, all perfect.
- **The catch:** feed it 50 TCGA breast tumours and it calls **92% of
  them "leukaemia"**; feed it 50 GTEx muscle samples and it calls **0%**
  "leukaemia". It learned to tell the TCGA project from the GTEx
  project. The top genes are pseudogenes (RN7SL182P, SETP10, HNRNPA1P5
  and friends) — features that track library prep and sample handling,
  not disease.
- **Verdict:** do not serve this model as a leukaemia predictor. It
  would call a breast tumour leukaemia.

## How to run

```bash
git clone https://github.com/0verdoz/leukemia-tcga-gtex.git
cd leukemia-tcga-gtex
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# Fetch the data from UCSC Xena Toil (phenotype + expression) —
# the data itself is not in this repo
venv/bin/python src/fetch_tcga_gtex.py
venv/bin/python src/fetch_tcga_expression.py

# Train (same pipeline as the Rahi v2 runs, 5 seeds)
venv/bin/python src/train_tcga.py

# Deep dive + the cross-tissue batch test that exposes the artefact
venv/bin/python src/evaluate_tcga.py
```

Python 3.12.

## What is in here

```
leukemia-tcga-gtex/
├── README.md                  this file
├── requirements.txt
├── .gitignore
├── src/
│   ├── fetch_tcga_gtex.py     phenotype + sample selection (Xena Toil)
│   ├── fetch_tcga_expression.py  TPM fetch, chunked + checkpointed
│   ├── fetch_cross_tissue.py  batch-test controls (BRCA + muscle)
│   ├── train_tcga.py          TCGA v1, same pipeline as Rahi v2
│   ├── evaluate_tcga.py       TCGA deep dive + batch test
│   └── save_tcga_model.py     save the fitted model
├── data/
│   └── tcga_gtex/             expression, labels, cross-tissue controls
│                              (fetched by the scripts, not in the repo)
└── results/
    ├── tcga_v1_metrics.json   TCGA v1 numbers (5 seeds)
    ├── tcga_deepdive.json     TCGA deep dive + batch-test verdict
    └── *_model.pkl            saved models (not in the repo)
```

## Data notes

- Source: UCSC Xena Toil recompute, cohort "TCGA TARGET GTEx",
  expression as log2(TPM+0.001). One artifact row (`sampleID`, not a
  gene) was dropped from the fetched matrix.
- The Frontiers 2023 paper this design follows used 150 AML vs 70
  controls; the current cohort has 173 LAML.
- TCGA has no normal-blood controls and GTEx has no leukaemia, so no
  same-project control exists inside this data — the confound can only
  be exposed with outside samples, which is what the batch test does.

## What would fix it

- Batch correction (e.g. ComBat) on the combined matrix, then re-test
  with the same cross-tissue check — the check, not the ROC-AUC, is the
  pass mark.
- Or a control cohort from TCGA itself — which does not exist for blood.
  The honest fix is a different dataset.
