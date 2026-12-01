"""Fetch TCGA-LAML + GTEx whole-blood sample lists from the UCSC Xena Toil hub.

The Toil recompute (TCGA TARGET GTEx cohort) processed TCGA and GTEx with the
same pipeline, which is what makes this comparison fair — the known trap with
TCGA-vs-GTEx is batch effects, and same-pipeline data is the defence.

Step 1 (this script): pull the phenotype table and pick the samples.
  - Cases: TCGA, primary disease = acute myeloid leukaemia (LAML).
    The Frontiers 2023 paper used 150 AML samples.
  - Controls: GTEx, tissue = Whole Blood. The paper used 70 controls.
Step 2 (next script): fetch TPM expression for exactly those samples.

Outputs: data/tcga_gtex/phenotype_all.csv, data/tcga_gtex/samples.json
"""

import json
import os

import pandas as pd
import xenaPython as x

HUB = "https://toil.xenahubs.net"
PHENO = "TcgaTargetGTEX_phenotype.txt"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "tcga_gtex")
os.makedirs(OUT, exist_ok=True)

# All sample IDs in the phenotype dataset.
samples = x.dataset_samples(HUB, PHENO, 30000)
print(f"phenotype samples: {len(samples)}")

fields = ["primary disease or tissue", "_study", "detailed_category",
          "_sample_type", "_primary_site", "_gender"]
rows = x.dataset_fetch(HUB, PHENO, samples, fields)
# dataset_fetch returns a dict {field: {sample: value}} for clinical matrices.
pheno = pd.DataFrame(rows)
print(f"phenotype shape: {pheno.shape}")
print("columns:", list(pheno.columns))
pheno.to_csv(os.path.join(OUT, "phenotype_all.csv"))

for col in ["_study", "primary disease or tissue"]:
    print(f"\n--- {col} value counts (top 20) ---")
    print(pheno[col].value_counts(dropna=False).head(20))

disease = pheno["primary disease or tissue"].fillna("").str.lower()
study = pheno["_study"].fillna("")
is_laml = disease.str.contains("myeloid") & (study == "TCGA")
is_blood = disease.str.contains("whole blood") & (study == "GTEx")
print(f"\nTCGA myeloid leukaemia samples: {int(is_laml.sum())}")
print(f"GTEx whole blood samples: {int(is_blood.sum())}")
print("detailed_category values among LAML picks:")
print(pheno.loc[is_laml, "detailed_category"].value_counts(dropna=False).head(10))
print("detailed_category values among whole-blood picks:")
print(pheno.loc[is_blood, "detailed_category"].value_counts(dropna=False).head(10))

# The paper used 150 AML + 70 GTEx. Take all LAML, and the first 70 whole
# blood by sample ID (deterministic) — same ratio as the paper.
laml_ids = sorted(pheno.index[is_laml].tolist())
blood_ids = sorted(pheno.index[is_blood].tolist())[:70]
print(f"\nselected: {len(laml_ids)} LAML + {len(blood_ids)} GTEx whole blood")
with open(os.path.join(OUT, "samples.json"), "w") as f:
    json.dump({"laml": laml_ids, "gtex_whole_blood": blood_ids}, f, indent=2)
print("saved data/tcga_gtex/samples.json")
