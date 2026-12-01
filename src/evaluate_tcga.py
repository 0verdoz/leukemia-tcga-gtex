"""TCGA deep dive — same treatment as the Rahi deep dive, plus the batch test.

Everything is refit in memory from the raw expression files (no pickle is
loaded): the seed-42 pipeline + GB+SMOTE champion, then

1. Sanity: the refit must reproduce the saved test numbers (ROC-AUC 1.0).
2. Threshold scan on the seed-42 test split.
3. Feature stability: refit preprocessing on each of the 5 seeds, count how
   many of the 200 selected genes appear in all 5 / in any.
4. THE BATCH TEST: run the champion on 50 TCGA breast tumours + 50 GTEx
   skeletal-muscle samples — neither is LAML nor blood. If the model calls
   the TCGA tumours "LAML" and the GTEx muscle "GTEx", it is a project
   detector, and the 1.0000 ROC-AUC is a batch artefact, not leukaemia
   biology. (The top genes are already suspicious: pseudogenes such as
   RN7SL182P, SETP10, HNRNPA1P5, RPS3AP28.)

Outputs: results/tcga_deepdive.json + printed summary.
"""

import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(BASE, "data", "tcga_gtex")
RESULTS = os.path.join(BASE, "results")
SEEDS = [42, 7, 123, 2024, 99]

expr = pd.read_csv(os.path.join(DATA, "expression.csv.gz"), index_col=0)
labels = pd.read_csv(os.path.join(DATA, "labels.csv")).set_index("sample")
labels = labels.loc[expr.index]
X = expr.values.astype(float)
y = labels["label"].values.astype(int)


def make_pipe():
    return Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])


def selected_genes(pipe):
    var_mask = pipe.named_steps["var"].get_support()
    sel_mask = pipe.named_steps["sel"].get_support()
    return expr.columns[var_mask][sel_mask].tolist()


# ------------------------------------------------------------------ 1. sanity: refit seed 42, reproduce test numbers
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
pipe42 = make_pipe()
pipe42.fit(X_tr, y_tr)
X_tr_p, X_te_p = pipe42.transform(X_tr), pipe42.transform(X_te)
X_s, y_s = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_tr_p, y_tr)
champion = HistGradientBoostingClassifier(random_state=42)
champion.fit(X_s, y_s)
proba_te = champion.predict_proba(X_te_p)[:, 1]
print(f"sanity — seed-42 test ROC-AUC: {roc_auc_score(y_te, proba_te):.4f} "
      f"(saved run said 1.0000 for GB no-SMOTE; SMOTE variant 0.9857 mean)", flush=True)

# ------------------------------------------------------------------ 2. threshold scan
print("\nthreshold scan (seed-42 test, n=49):", flush=True)
thresh = {}
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pred = (proba_te >= t).astype(int)
    acc = accuracy_score(y_te, pred)
    rl = ((pred == 1) & (y_te == 1)).sum() / max((y_te == 1).sum(), 1)
    rg = ((pred == 0) & (y_te == 0)).sum() / max((y_te == 0).sum(), 1)
    thresh[str(t)] = {"accuracy": round(float(acc), 4),
                      "recall_LAML": round(float(rl), 4),
                      "recall_GTEx": round(float(rg), 4)}
    print(f"  t={t}: acc {acc:.3f} | recall LAML {rl:.3f} | recall GTEx {rg:.3f}")

# ------------------------------------------------------------------ 3. feature stability across seeds
gene_sets = []
for seed in SEEDS:
    X_tr_s, _, y_tr_s, _ = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    p = make_pipe()
    p.fit(X_tr_s, y_tr_s)
    gene_sets.append(set(selected_genes(p)))
all5 = set.intersection(*gene_sets)
any1 = set.union(*gene_sets)
print(f"\nfeature stability: {len(all5)}/200 genes in all 5 seeds, "
      f"{len(any1)} in any seed", flush=True)

# ------------------------------------------------------------------ 4. the batch test
ct = pd.read_csv(os.path.join(DATA, "cross_tissue_expression.csv.gz"),
                 index_col=0)
ct_samples = json.load(open(os.path.join(DATA, "cross_tissue_samples.json")))
brca_ids = ct_samples["tcga_brca"]
muscle_ids = ct_samples["gtex_muscle"]
# Align columns to the training feature order, then transform + predict.
ct = ct[expr.columns]
ct_p = pipe42.transform(ct.values.astype(float))
ct_proba = champion.predict_proba(ct_p)[:, 1]
ct_pred = (ct_proba >= 0.5).astype(int)
is_brca = np.array([s in set(brca_ids) for s in ct.index])
batch = {}
for name, mask in [("TCGA-BRCA tumour", is_brca), ("GTEx muscle", ~is_brca)]:
    frac_laml = float(ct_pred[mask].mean())
    mean_p = float(ct_proba[mask].mean())
    batch[name] = {"n": int(mask.sum()),
                   "fraction_called_LAML": round(frac_laml, 4),
                   "mean_P_LAML": round(mean_p, 4)}
    print(f"\n{name}: n={int(mask.sum())} | called LAML: {frac_laml:.2%} | "
          f"mean P(LAML)={mean_p:.3f}", flush=True)

verdict = (
    "PROJECT DETECTOR" if batch["TCGA-BRCA tumour"]["fraction_called_LAML"] > 0.5
    and batch["GTEx muscle"]["fraction_called_LAML"] < 0.5
    else "MIXED / NOT A PURE PROJECT SIGNAL"
)
print(f"\nverdict: {verdict}")

with open(os.path.join(RESULTS, "tcga_deepdive.json"), "w") as f:
    json.dump({
        "sanity_seed42_test_roc_auc": round(float(roc_auc_score(y_te, proba_te)), 4),
        "threshold_scan": thresh,
        "feature_stability": {"in_all_5_seeds": len(all5),
                              "in_any_seed": len(any1)},
        "batch_test": batch,
        "verdict": verdict,
    }, f, indent=2)
print("\nresults written to results/tcga_deepdive.json")
