"""Save the seed-42 preprocessing pipeline (needed to score new samples)
and fetch cross-tissue control expression for the batch-effect test.

The batch test: the TCGA classifier separates LAML from GTEx blood with
ROC-AUC 1.0000 on every model and every seed, and its top genes are
pseudogenes (RN7SL182P, SETP10, HNRNPA1P5, RPS3AP28, ...). That smells like
a TCGA-vs-GTEx project signal, not leukaemia biology. The decisive test is
to run the trained model on samples that are neither LAML nor blood:
  - 50 TCGA breast-cancer primary tumours (same project as LAML, different
    disease and tissue)
  - 50 GTEx skeletal-muscle samples (same project as the controls, different
    tissue)
If the model calls the TCGA tumours "LAML" and the GTEx muscle "GTEx", it
is a project detector. If it calls both mostly "GTEx" (not leukaemia), the
signal is closer to disease.

Outputs: results/tcga_v1_pipeline.pkl, data/tcga_gtex/cross_tissue_expression.csv.gz
"""

import json
import os

import pandas as pd
import xenaPython as x

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(BASE, "data", "tcga_gtex")
RESULTS = os.path.join(BASE, "results")

# --- sample selection from the phenotype file already on disk
ph = pd.read_csv(os.path.join(DATA, "phenotype.txt.gz"), sep="\t",
                 encoding="latin-1")
d = ph["primary disease or tissue"].fillna("")
brca = ph[(ph["_study"] == "TCGA")
          & (d == "Breast Invasive Carcinoma")
          & (ph["_sample_type"] == "Primary Tumor")]
muscle = ph[(ph["_study"] == "GTEX") & (d == "Muscle - Skeletal")]
brca_ids = sorted(brca["sample"].tolist())[:50]
muscle_ids = sorted(muscle["sample"].tolist())[:50]
print(f"controls: {len(brca_ids)} TCGA-BRCA tumours + {len(muscle_ids)} GTEx muscle")
json.dump({"tcga_brca": brca_ids, "gtex_muscle": muscle_ids},
          open(os.path.join(DATA, "cross_tissue_samples.json"), "w"), indent=2)

# --- fetch expression for those 100 samples, all genes, chunked
HUB = "https://toil.xenahubs.net"
DS = "TcgaTargetGtex_rsem_gene_tpm"
samples = brca_ids + muscle_ids
genes = x.dataset_field(HUB, DS)
print(f"genes: {len(genes)}")
CHUNK = 10000
frames = []
for i in range(0, len(genes), CHUNK):
    part = genes[i:i + CHUNK]
    print(f"chunk {i}-{i + len(part)}: fetching...", flush=True)
    rows = x.dataset_fetch(HUB, DS, samples, part)
    frames.append(pd.DataFrame(rows, index=part, columns=samples).T)
expr = pd.concat(frames, axis=1)
if "sampleID" in expr.columns:
    expr = expr.drop(columns=["sampleID"])
print(f"cross-tissue expression shape: {expr.shape}")
print(f"value range: {expr.values.min():.3f} to {expr.values.max():.3f}, "
      f"missing: {int(expr.isna().sum().sum())}")
expr.to_csv(os.path.join(DATA, "cross_tissue_expression.csv.gz"),
            compression="gzip")
print("saved data/tcga_gtex/cross_tissue_expression.csv.gz")
