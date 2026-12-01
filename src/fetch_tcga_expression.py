"""Fetch Toil TPM expression for the 243 selected samples (173 LAML + 70 GTEx).

Notes from probing the hub:
- The Toil TPM matrix on Xena is stored as log2(TPM + 0.001): values run
  from -9.966 (= log2(0.001), i.e. zero expression) upward. No further log
  transform is needed; treat -9.966 as the zero floor.
- dataset_fetch returns a list of lists: one row per gene, values in the
  order the samples were passed. 60,499 genes (Ensembl IDs with versions).
- Fetched in 6 chunks of ~10k genes with a checkpoint file per chunk, so a
  dropped connection only loses the current chunk.

Outputs: data/tcga_gtex/expression.csv.gz (samples x genes, log2 TPM),
         data/tcga_gtex/labels.csv (sample, label, source)
"""

import json
import os

import pandas as pd
import xenaPython as x

HUB = "https://toil.xenahubs.net"
DS = "TcgaTargetGtex_rsem_gene_tpm"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "tcga_gtex")
CHUNKS = os.path.join(OUT, "chunks")
os.makedirs(CHUNKS, exist_ok=True)

with open(os.path.join(OUT, "samples.json")) as f:
    sel = json.load(f)
samples = sel["laml"] + sel["gtex_whole_blood"]
labels = pd.DataFrame({
    "sample": samples,
    "label": [1] * len(sel["laml"]) + [0] * len(sel["gtex_whole_blood"]),
    "source": ["TCGA-LAML"] * len(sel["laml"]) + ["GTEx-WholeBlood"] * len(sel["gtex_whole_blood"]),
})
labels.to_csv(os.path.join(OUT, "labels.csv"), index=False)
print(f"samples: {len(samples)} ({len(sel['laml'])} LAML, {len(sel['gtex_whole_blood'])} GTEx)")

genes = x.dataset_field(HUB, DS)
print(f"genes: {len(genes)}")

CHUNK = 10000
frames = []
for i in range(0, len(genes), CHUNK):
    part = genes[i:i + CHUNK]
    ckpt = os.path.join(CHUNKS, f"genes_{i}_{i + len(part)}.csv.gz")
    if os.path.exists(ckpt):
        print(f"chunk {i}-{i + len(part)}: loading checkpoint")
        frames.append(pd.read_csv(ckpt, index_col=0))
        continue
    print(f"chunk {i}-{i + len(part)}: fetching...", flush=True)
    rows = x.dataset_fetch(HUB, DS, samples, part)
    df = pd.DataFrame(rows, index=part, columns=samples).T
    df.to_csv(ckpt, compression="gzip")
    frames.append(df)
    print(f"chunk {i}-{i + len(part)}: saved ({df.shape})", flush=True)

expr = pd.concat(frames, axis=1)
# The matrix ships one non-gene row called 'sampleID' (an artifact of the
# Xena export — one value per sample, up to 19031, not expression). Drop it.
if "sampleID" in expr.columns:
    expr = expr.drop(columns=["sampleID"])
    print("dropped artifact row 'sampleID'")
print(f"expression shape: {expr.shape}")
print(f"missing values: {int(expr.isna().sum().sum())}")
print(f"value range: {expr.min().min():.3f} to {expr.max().max():.3f}")
print(f"values at zero floor (-9.966): {(expr <= -9.965).sum().sum()}")
expr.to_csv(os.path.join(OUT, "expression.csv.gz"), compression="gzip")
print("saved data/tcga_gtex/expression.csv.gz")
