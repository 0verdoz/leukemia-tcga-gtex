"""Confusion matrices for every TCGA model on unseen (held-out) data.

Two kinds of unseen-data test, both with TP/FP/TN/FN counted out of n:
1. Held-out pooled: the same stratified 80/20 splits as train_tcga.py
   (seeds 42, 7, 123, 2024, 99), predictions pooled across the 5 test
   sets (n = 245: 175 LAML + 70 GTEx). Classical models are REFIT with
   the exact train_tcga.py recipe. FNN/RNN are NOT refit: their
   confusion matrices are reconstructed from the recorded per-seed
   recalls in tcga_v1_metrics.json, and the reconstruction is verified
   exactly - every seed's accuracy and precision must match the
   recorded values to 4 decimals, or the config is reported as missing,
   not guessed.
2. Cross-tissue external test: the 50 TCGA breast tumours + 50 GTEx
   skeletal-muscle samples from evaluate_tcga.py (already cached in
   data/tcga_gtex, nothing re-downloaded). The champion (GB+SMOTE,
   seed-42 pipeline) is refit, plus RF+SMOTE, GB no-SMOTE and LR+SMOTE
   on the same pipeline. Every cross-tissue sample is NOT LAML, so
   TP = 0 and FN = 0 by construction - the FP/TN split is the whole
   story: FP is a sample from another project wrongly called leukaemia.

Positive class: LAML (1). TP = LAML called LAML. FP = GTEx called
LAML. TN = GTEx called GTEx. FN = LAML missed (called GTEx).
Threshold 0.5 for every model, as in train_tcga.py.
Run with the leukemia-classifier venv (this repo has no own venv; the
packages are the same as its requirements.txt).
Writes results/confusion_matrices.json. Refits from the raw files only;
never loads a .pkl.
"""

import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = [42, 7, 123, 2024, 99]
BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(BASE, "data", "tcga_gtex")
RESULTS = os.path.join(BASE, "results")
os.makedirs(RESULTS, exist_ok=True)

expr = pd.read_csv(os.path.join(DATA, "expression.csv.gz"), index_col=0)
labels = pd.read_csv(os.path.join(DATA, "labels.csv")).set_index("sample")
labels = labels.loc[expr.index]
X = expr.values.astype(float)
y = labels["label"].values.astype(int)   # 1 = LAML, 0 = GTEx whole blood
print(f"data: {X.shape[0]} samples x {X.shape[1]} genes | "
      f"LAML {int(y.sum())} / GTEx {int((y == 0).sum())}", flush=True)


def preprocess(X_train, y_train, X_test):
    pipe = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X_train, y_train)
    return pipe, pipe.transform(X_train), pipe.transform(X_test)


def fit_sklearn(kind, X_train, y_train, use_smote, seed):
    """Copied verbatim from train_tcga.py."""
    if use_smote:
        X_train, y_train = SMOTE(random_state=seed, k_neighbors=5).fit_resample(
            X_train, y_train)
        cw = None
    else:
        cw = "balanced"
    if kind == "random_forest":
        m = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample" if cw else None,
            random_state=seed, n_jobs=-1)
    elif kind == "gradient_boosting":
        m = HistGradientBoostingClassifier(
            class_weight="balanced" if cw else None, random_state=seed)
    else:
        m = LogisticRegression(class_weight="balanced" if cw else None,
                               max_iter=2000, random_state=seed)
    m.fit(X_train, y_train)
    return m


def cm_from_labels(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    n = tp + fp + tn + fn
    assert n == len(y_true), "count mismatch"
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": n,
            "correct": tp + tn,
            "accuracy": round((tp + tn) / n, 4) if n else None}


def pool(cms):
    tp = sum(c["TP"] for c in cms)
    fp = sum(c["FP"] for c in cms)
    tn = sum(c["TN"] for c in cms)
    fn = sum(c["FN"] for c in cms)
    n = tp + fp + tn + fn
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": n,
            "correct": tp + tn,
            "accuracy": round((tp + tn) / n, 4) if n else None}


def derive_cm(rows, n_pos, n_neg):
    """Rebuild per-seed confusion matrices from recorded per-seed metrics.

    recall_LAML = TP / n_pos, recall_GTEx = TN / n_neg, accuracy =
    (TP + TN) / (n_pos + n_neg), precision_LAML = TP / (TP + FP). All
    recorded to 4 decimals, so TP and TN are recovered exactly and the
    rebuild is checked three ways per seed. Raises if any check fails.
    """
    cms = []
    for r in rows:
        tp = int(round(r["recall_LAML"] * n_pos))
        tn = int(round(r["recall_GTEx"] * n_neg))
        fn = n_pos - tp
        fp = n_neg - tn
        assert abs(r["recall_LAML"] - tp / n_pos) < 0.00006, f"recall_LAML mismatch {r}"
        assert abs(r["recall_GTEx"] - tn / n_neg) < 0.00006, f"recall_GTEx mismatch {r}"
        assert round((tp + tn) / (n_pos + n_neg), 4) == r["accuracy"], \
            f"accuracy mismatch {r}"
        if tp + fp > 0:
            assert round(tp / (tp + fp), 4) == r["precision_LAML"], \
                f"precision mismatch {r}"
        else:
            assert r["precision_LAML"] == 0.0, f"precision mismatch {r}"
        cms.append(cm_from_labels(
            np.array([1] * n_pos + [0] * n_neg),
            np.array([1] * tp + [0] * fn + [0] * tn + [1] * fp)))
    return cms


# ------------------------------------------------------------- 1. held-out pooled
splits = []
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    _, X_tr_p, X_te_p = preprocess(X_tr, y_tr, X_te)
    splits.append((seed, X_tr_p, X_te_p, y_tr, y_te))
    print(f"seed {seed}: train {X_tr_p.shape} test {X_te_p.shape} "
          f"(test LAML {int((y_te == 1).sum())}, GTEx {int((y_te == 0).sum())})",
          flush=True)

recorded = json.load(open(os.path.join(RESULTS, "tcga_v1_metrics.json")))["per_seed"]

held_out = {}
for kind in ["random_forest", "gradient_boosting", "logistic_regression"]:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__no_smote"
        per_seed = []
        for seed, X_tr_p, X_te_p, y_tr, y_te in splits:
            m = fit_sklearn(kind, X_tr_p, y_tr, use_smote, seed)
            proba = m.predict_proba(X_te_p)[:, 1]
            per_seed.append(cm_from_labels(y_te, (proba >= 0.5).astype(int)))
        try:
            derived = derive_cm(recorded[key], 35, 14)
            match = all(a == b for a, b in zip(per_seed, derived))
        except AssertionError as exc:
            print(f"WARNING {key}: derivation check failed: {exc}", flush=True)
            match = False
        held_out[key] = {
            "method": "refit (exact train_tcga.py recipe)",
            "refit_matches_recorded": match,
            "per_seed": per_seed,
            "pooled": pool(per_seed),
        }
        p = held_out[key]["pooled"]
        print(f"{key}: pooled {p['correct']} correct out of {p['n']} "
              f"(acc {p['accuracy']}) TP {p['TP']} FP {p['FP']} "
              f"TN {p['TN']} FN {p['FN']} | refit matches recorded: {match}",
              flush=True)

for kind in ["fnn", "rnn"]:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__class_weight"
        try:
            per_seed = derive_cm(recorded[key], 35, 14)
            held_out[key] = {
                "method": "derived from recorded per-seed metrics (exact, verified)",
                "per_seed": per_seed,
                "pooled": pool(per_seed),
            }
            p = held_out[key]["pooled"]
            print(f"{key}: pooled {p['correct']} correct out of {p['n']} "
                  f"(acc {p['accuracy']}) TP {p['TP']} FP {p['FP']} "
                  f"TN {p['TN']} FN {p['FN']} (derived, verified)", flush=True)
        except AssertionError as exc:
            print(f"WARNING {key}: derivation FAILED, numbers NOT reported: {exc}",
                  flush=True)
            held_out[key] = {"method": "derivation failed - not reported",
                             "error": str(exc)}

# ------------------------------------------------------------- 2. cross-tissue external test
# Same as evaluate_tcga.py: seed-42 pipeline + GB+SMOTE champion, plus
# RF+SMOTE, GB no-SMOTE and LR+SMOTE on the same pipeline. Data already
# cached in data/tcga_gtex - nothing re-downloaded.
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
pipe42, X_tr_p, X_te_p = preprocess(X_tr, y_tr, X_te)

ct = pd.read_csv(os.path.join(DATA, "cross_tissue_expression.csv.gz"),
                 index_col=0)
ct_samples = json.load(open(os.path.join(DATA, "cross_tissue_samples.json")))
brca_ids = ct_samples["tcga_brca"]
muscle_ids = ct_samples["gtex_muscle"]
assert set(ct.columns) == set(expr.columns), "cross-tissue columns differ"
ct = ct[expr.columns]
ct_p = pipe42.transform(ct.values.astype(float))
is_brca = np.array([s in set(brca_ids) for s in ct.index])
print(f"cross-tissue: {len(ct)} samples "
      f"({int(is_brca.sum())} TCGA-BRCA, {int((~is_brca).sum())} GTEx muscle)",
      flush=True)

X_s, y_s = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_tr_p, y_tr)
champion = HistGradientBoostingClassifier(random_state=42)
champion.fit(X_s, y_s)

cross = {}
for name, model in [
    ("gradient_boosting__smote (champion)", champion),
    ("random_forest__smote", fit_sklearn("random_forest", X_tr_p, y_tr, True, 42)),
    ("gradient_boosting__no_smote", fit_sklearn("gradient_boosting", X_tr_p, y_tr, False, 42)),
    ("logistic_regression__smote", fit_sklearn("logistic_regression", X_tr_p, y_tr, True, 42)),
]:
    proba = model.predict_proba(ct_p)[:, 1]
    pred = (proba >= 0.5).astype(int)
    # All 100 cross-tissue samples are NOT LAML: y_true is all 0.
    overall = cm_from_labels(np.zeros(len(ct), dtype=int), pred)
    per_group = {
        "TCGA-BRCA tumour": cm_from_labels(
            np.zeros(int(is_brca.sum()), dtype=int), pred[is_brca]),
        "GTEx muscle": cm_from_labels(
            np.zeros(int((~is_brca).sum()), dtype=int), pred[~is_brca]),
    }
    cross[name] = {"per_group": per_group, "overall": overall}
    print(f"cross-tissue {name}: BRCA called LAML "
          f"{per_group['TCGA-BRCA tumour']['FP']}/50, muscle called LAML "
          f"{per_group['GTEx muscle']['FP']}/50, overall accuracy "
          f"{overall['accuracy']} ({overall['correct']} correct out of "
          f"{overall['n']})", flush=True)

out = {
    "positive_class": "LAML (1 = LAML, 0 = GTEx whole blood)",
    "threshold": 0.5,
    "seeds": SEEDS,
    "test_size_per_seed": {"n": 49, "n_LAML": 35, "n_GTEx": 14},
    "held_out_pooled": held_out,
    "cross_tissue": {
        "note": ("All 100 cross-tissue samples are NOT LAML, so TP = 0 and "
                 "FN = 0 by construction. FP is a sample from another "
                 "project wrongly called leukaemia."),
        "n": 100,
        "per_model": cross,
    },
}
with open(os.path.join(RESULTS, "confusion_matrices.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nresults written to results/confusion_matrices.json")
