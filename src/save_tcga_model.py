"""Fix-up for the train_tcga.py save step (crashed on a mask-length bug).

Reproduces the exact seed-42 split + pipeline from train_tcga.py, fits the
GB+SMOTE champion, saves the model + its 200 selected genes, and prints the
top genes by F-statistic and by model importance — the first look at whether
the perfect 1.0 separation is disease biology or a TCGA-vs-GTEx batch signal.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "tcga_gtex")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

expr = pd.read_csv(os.path.join(DATA, "expression.csv.gz"), index_col=0)
labels = pd.read_csv(os.path.join(DATA, "labels.csv")).set_index("sample")
labels = labels.loc[expr.index]
X = expr.values.astype(float)
y = labels["label"].values.astype(int)

X_tr, _, y_tr, _ = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
pipe = Pipeline([
    ("imputer", KNNImputer(n_neighbors=5)),
    ("var", VarianceThreshold(threshold=1e-4)),
    ("sel", SelectKBest(score_func=f_classif, k=200)),
    ("scaler", StandardScaler()),
])
pipe.fit(X_tr, y_tr)
X_tr_p = pipe.transform(X_tr)

X_tr_s, y_tr_s = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_tr_p, y_tr)
m = HistGradientBoostingClassifier(class_weight=None, random_state=42)
m.fit(X_tr_s, y_tr_s)
joblib.dump(m, os.path.join(RESULTS, "tcga_v1_model.pkl"))

var_mask = pipe.named_steps["var"].get_support()
sel_mask = pipe.named_steps["sel"].get_support()
genes = expr.columns[var_mask][sel_mask].tolist()
with open(os.path.join(RESULTS, "tcga_v1_selected_genes.txt"), "w") as f:
    f.write("\n".join(genes))
print(f"saved tcga_v1_model.pkl + {len(genes)} selected genes")

scores = pipe.named_steps["sel"].scores_[sel_mask]
order = np.argsort(scores)[::-1]
print("\ntop 20 selected genes by F-statistic (seed 42):")
for i in order[:20]:
    print(f"  {genes[i]:25s} F={scores[i]:.1f}")

# Permutation importance is slow on 200 features; use the GB model only if it
# exposes importances — HistGB has none, so report the F ranking above and
# the mean expression gap per top gene instead.
X_laml = X[y == 1]
X_gtex = X[y == 0]
print("\ntop 10 by |mean LAML - mean GTEx| in log2 TPM (raw scale):")
gaps = {}
for g in genes:
    col = expr[g].values
    gaps[g] = abs(col[y == 1].mean() - col[y == 0].mean())
for g, gap in sorted(gaps.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  {g:25s} gap={gap:.2f}  mean LAML={expr[g].values[y == 1].mean():.2f}"
          f"  mean GTEx={expr[g].values[y == 0].mean():.2f}")
