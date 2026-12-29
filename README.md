# immunome-fusion

A latent-fusion model over HLA, KIR, TAP, MIC and immune-relevant germline
variants, trained by masked-token reconstruction to produce a patient-level
embedding for unsupervised clustering.

> **Status:** research code released alongside the conference abstract below.

## What it does

Each patient is a *set* of tokens rather than a fixed feature vector: one token
per observed allele (HLA / KIR / TAP / MIC, two-field resolution) and one per
variant gene-and-consequence pair. Modalities were typed on different subsets of
the cohort, so most patients are missing one or more, and the model absorbs that
rather than imputing it.

Tokens are embedded with a modality (segment) identifier, fused by
cross-attention from a bank of learned latent queries, then refined by a
mixture-of-experts attention block with set-level and token-level routing.
Per-modality decoders reconstruct masked tokens; the latent is the object of
interest, reconstruction only the training signal.

| Class | Latent | Clustering | Notes |
|---|---|---|---|
| `HLAKIRCont` | continuous | post hoc (GMM works well) | default; robust to tune |
| `HLAKIR` | discrete, Gumbel top-1 over 32 codes | end-to-end | difficult to tune |

`pretrain()` trains `HLAKIRCont`. `pretrain_adv()` trains `HLAKIR` with a
discriminator on the latent (`AEDiscriminatorX`) predicting the mutation-data
source, plus a confusion loss pushing the encoder toward source agnostic embeddings.

## Input

One TSV, one row per patient. Empty strings mark absent modalities
(`pd.read_csv(...).fillna("")`).

| Column | Contents |
|---|---|
| `allele` | comma-separated allele tokens, e.g. `HLA-A*01:01,KIR2DL1*003,MICA*008:01` |
| `mut` | comma-separated `GENE_consequence` tokens, e.g. `CFH_missense_variant` |
| `mutSource` | provenance of the variant calls; `''` where variants are absent |
| `disease` | diagnosis label; metadata |

Modality streams are split out of `allele` by regex, so the `HLA-` / `KIR` /
`TAP` / `MIC` prefixes are load-bearing. Vocabularies are built from the data at
run time and written beside the model as `*_token.tsv`.


## Additional notes
Trained with TF 2.15, difficult to tune with the deep-clustering, fall back to 
continuous embeddings as default

## Data
Sample data of N=10 included

## Citation
Durmaz A, et al. "Geno-Immunome" of aplastic anemia defines complex genetic
context facilitating disease. *Blood*. 2026;148:39.
