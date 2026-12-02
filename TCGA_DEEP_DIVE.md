# TCGA+GTEx deep dive

The full findings behind the TCGA+GTEx AML classifier: the data, the
held-out numbers, the threshold and feature checks, and the
cross-tissue test that exposes the perfect score as a batch artefact.
Plain language throughout; every number here is in
`results/tcga_v1_metrics.json`, `results/tcga_deepdive.json` or
`results/confusion_matrices.json`.

## The data

173 TCGA-LAML samples and 70 GTEx whole-blood samples, 60,498
Ensembl genes, RNA-seq as log2(TPM+0.001) from the UCSC Xena Toil
recompute (cohort "TCGA TARGET GTEx"). Zero missing values. The
imbalance is 71/29 (LAML vs GTEx), milder than Rahi's 88/12.

The design flaw is in the data, not the code: every leukaemia sample
comes from TCGA and every control comes from GTEx. Any difference
between the two projects - library prep, sample handling, sequencing
centre - is perfectly lined up with the disease label. A model can
score 1.0000 by learning the project, without learning leukaemia.

## The pipeline

Same pipeline as the Rahi v2 runs: KNN imputation, variance filter,
SelectKBest 200 genes, scaler, then the model (SMOTE where used,
applied to training data only). 5 seeds (42, 7, 123, 2024, 99),
stratified 80/20. Each seed holds out 49 samples (35 LAML, 14
GTEx); pooled across seeds n = 245 (175 LAML, 70 GTEx). Every call
at threshold 0.5.

## Held-out results - the perfect score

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

Confusion matrices on the pooled held-out set (n = 245):

| Model | TP | FP | TN | FN | Correct out of 245 |
|---|---|---|---|---|---|
| Random Forest, no SMOTE | 175 | 0 | 70 | 0 | 245 |
| Random Forest + SMOTE | 175 | 0 | 70 | 0 | 245 |
| Gradient Boosting, no SMOTE | 175 | 0 | 70 | 0 | 245 |
| Logistic Regression, no SMOTE | 175 | 0 | 70 | 0 | 245 |
| Logistic Regression + SMOTE | 175 | 0 | 70 | 0 | 245 |
| FNN + SMOTE | 175 | 0 | 70 | 0 | 245 |
| RNN + SMOTE | 175 | 0 | 70 | 0 | 245 |
| FNN, class weights | 174 | 0 | 70 | 1 | 244 |
| RNN, class weights | 174 | 0 | 70 | 1 | 244 |
| Gradient Boosting + SMOTE | 175 | 2 | 68 | 0 | 243 |

Seven configs get all 245 right. Only Gradient Boosting + SMOTE
(the champion used for the batch test) makes held-out mistakes at
all: 2 GTEx controls called LAML.

Reading it: these numbers look perfect and prove almost nothing.
The test set keeps the same split as the training data - LAML from
TCGA, controls from GTEx - so a model that learned the project
scores perfectly here. A held-out test only tests generalisation
when the test data can surprise the model. Here it cannot, because
the confound is in every split. That is why the next test matters
more than this table.

## Threshold scan - nothing to tune

The Gradient Boosting champion scores accuracy 1.0000, LAML recall
1.0000 and GTEx recall 1.0000 at every threshold from 0.3 to 0.9
(on the seed-42 test split). There is nothing to tune: the two
groups separate so cleanly that the threshold does not matter. A
threshold scan that flat is itself a warning - real biology is
rarely this clean. It is consistent with the model separating
projects, not disease.

## Feature stability

143 of the 200 selected genes appear in all 5 seeds; 268 appear in
at least one seed. The selection is fairly stable, which is
expected: the project difference is a strong, stable signal, so
the same genes get picked every time. Stability here is not
evidence of biology - a batch effect is stable too.

The top genes are pseudogenes (RN7SL182P, SETP10, HNRNPA1P5,
RPS3AP28, RPL31P19 and friends) and uncharacterised transcripts -
not leukaemia biology. No CD34, KIT, FLT3 or NPM1-type marker sits
on top. Pseudogenes are exactly the features most sensitive to
differences in library prep and sample handling between projects.

## The cross-tissue test - the one that matters

50 TCGA breast tumours plus 50 GTEx skeletal-muscle samples.
Neither is LAML and neither is blood. Every sample here is NOT
LAML, so TP = 0 and FN = 0 by construction for every model. The FP
column is the whole story: a false positive is a sample from
another project wrongly called leukaemia.

| Model | FP | TN | Correct out of 100 | Accuracy | Mean P(LAML) on breast tumours | Mean P(LAML) on muscle |
|---|---|---|---|---|---|---|
| Random Forest + SMOTE | 0 | 100 | 100 | 1.0000 | 0.09 | 0.06 |
| Logistic Regression + SMOTE | 0 | 100 | 100 | 1.0000 | 0.01 | 0.00 |
| Gradient Boosting, no SMOTE | 45 | 55 | 55 | 0.5500 | 0.90 | 0.00 |
| Gradient Boosting + SMOTE (champion) | 46 | 54 | 54 | 0.5400 | 0.92 | 0.00 |

Gradient Boosting calls 46 of 50 breast tumours leukaemia, and
confidently (mean probability 0.92, max 1.00), while calling all 50
muscle samples correctly (mean probability 0.00). It is not guessing
at random: it learned "TCGA means leukaemia". That is the project
detector, and it is why the 1.0000 held-out score cannot be trusted
as leukaemia biology for the Gradient Boosting champion.

Random Forest and Logistic Regression pass the same check: 0 of 50
breast tumours called leukaemia, confidently (mean probability 0.09
and 0.01, max 0.18 and 0.17, far below the 0.5 call line). This is
the new finding, and it changes the verdict in one important way:
the project-detector problem belongs to the Gradient Boosting
model, not to every model on this data.

But passing this one check does not prove Random Forest or Logistic
Regression learned real leukaemia biology either. The check only
tests one direction of the confound (TCGA samples that are not
leukaemia). The other direction cannot be tested at all: there is
no GTEx sample with leukaemia and no TCGA normal-blood sample in
this data. Until a same-project control exists, the honest statement
is that the TCGA models disagree on external data, and the perfect
held-out scores are not proof of anything on their own.

## Verdict

PROJECT DETECTOR - for the Gradient Boosting champion, proven by
the cross-tissue test. Do not serve any model from this repo as a
leukaemia predictor. The held-out 1.0000 is a batch artefact; the
cross-tissue test is the real result, and even the models that pass
it have not been proven to learn leukaemia biology, because the
reverse confound cannot be tested in this data.

## What would fix it

- Batch correction (e.g. ComBat) on the combined matrix, then
  re-test with the same cross-tissue check - the check, not the
  ROC-AUC, is the pass mark.
- Or a control cohort from TCGA itself - which does not exist for
  blood. The honest fix is a different dataset.
- Or train on Rahi-style data only and use TCGA+GTEx as an external
  validation set after correction - never as the training set alone.

## Files

- `src/train_tcga.py`, `results/tcga_v1_metrics.json` - the v1 runs
- `src/evaluate_tcga.py`, `results/tcga_deepdive.json` - this deep
  dive and the batch test
- `src/compute_confusion.py`, `results/confusion_matrices.json` -
  confusion matrices, held-out + cross-tissue
- Comparison with Rahi:
  [COMPARISON.md](https://github.com/0verdoz/leukemia-classifier/blob/main/COMPARISON.md)
- Unseen-data tests for both repos:
  [EXTERNAL_TESTS.md](https://github.com/0verdoz/leukemia-classifier/blob/main/EXTERNAL_TESTS.md)
