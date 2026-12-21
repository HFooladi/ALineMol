# Datasets: data card

This card describes the eight binary classification datasets behind every number in the paper
(Fooladi, Vu, Mathea & Kirchmair, *J. Chem. Inf. Model.* 65, 9871 (2025),
[doi:10.1021/acs.jcim.5c00475](https://doi.org/10.1021/acs.jcim.5c00475)). The data is not in
git. In this checkout it is frozen and hashed; see `provenance/README.md`. Every count below was
read from the frozen files.

## Datasets

| dataset | property (assay) | label 1 means | source | raw → curated | positives |
|---|---|---|---|---|---|
| `CYP1A2` | CYP1A2 inhibition | inhibitor | TDC `CYP1A2_Veith` (Veith et al. 2009) | 12,579 → 12,535 | 46.4 % |
| `CYP2C9` | CYP2C9 inhibition | inhibitor | TDC `CYP2C9_Veith` (Veith et al. 2009) | 12,092 → 12,033 | 33.5 % |
| `CYP2C19` | CYP2C19 inhibition | inhibitor | TDC `CYP2C19_Veith` (Veith et al. 2009) | 12,665 → 12,613 | 46.1 % |
| `CYP2D6` | CYP2D6 inhibition | inhibitor | TDC `CYP2D6_Veith` (Veith et al. 2009) | 13,130 → 6,514\* → 6,493 | 38.5 % |
| `CYP3A4` | CYP3A4 inhibition | inhibitor | TDC `CYP3A4_Veith` (Veith et al. 2009) | 12,328 → 12,278 | 41.5 % |
| `HIV` | inhibition of HIV replication | active | TDC `HIV` (DTP AIDS Antiviral Screen, via MoleculeNet) | 41,127 → 5,007\* → 4,980 | 28.5 % |
| `AMES` | Ames bacterial mutagenicity | mutagenic | TDC `AMES` (Xu et al. 2012) | 7,278† → 7,157 | 54.6 % |
| `HERG` | hERG channel blockade | blocker (< 10 µM) | TDC `hERG_Karim` (Karim et al. 2021) | 13,445 → 12,890 | 50.1 % |

\* **Down-sampled before curation.** These two sets are strongly imbalanced as distributed
(CYP2D6: 2,514 positives of 13,130; HIV: 1,443 of 41,127). All positives were kept and the
negatives were sampled down to 4,000 (CYP2D6) and 3,564 (HIV). The `index` column of
`<dataset>_simplified.csv` holds each kept molecule's row number in the full TDC file, so the
subset is exactly recoverable. The sampling seed is not recorded, so the subset cannot be re-drawn
from the full file. The full files are kept as
`datasets/TDC/<dataset>_TE01/<dataset>_simplified_original.csv`.

† The file as downloaded has 7,278 rows and 7,255 distinct SMILES; TDC states 7,255 compounds.

`HERG` is the Karim et al. set only. The other hERG files in `datasets/TDC/HERG/` (`herg.tab`,
`herg_central.tab`) were not used.

**Present but not in the paper.** `datasets/` also holds BBB, DILI, HIA and PGP from TDC, and
folders for MoleculeNet, Biogen and ChEMBL sets. They are covered by the hash manifest with the tag
`other`. The paper grid is exactly the eight datasets in `datasets/config.yml`.

## Files

All under `datasets/TDC/<dataset>/`:

- `<dataset>_simplified.csv`: the raw table with columns renamed to `smiles`, `label` (plus
  `index` for the two down-sampled sets). Row count equals the "raw" column above.
- `<dataset>_standardize.csv`: the curated table used everywhere, one row per molecule:
  - `smiles`: standardized canonical SMILES.
  - `label`: 0 or 1.
- `split/<splitter>/train_<k>.csv`, `test_<k>.csv`, for k = 0–9: the split files, same two
  columns. `config.json` in the same folder records the requested test size and, per fold, the
  realised sizes and the fraction of positives.
- `Jaccard_distance.npy`: the full pairwise Tanimoto distance matrix (float64, N × N) on ECFP
  fingerprints (radius 2, 2,048 bits). Row order is the row order of `<dataset>_standardize.csv`.
  About 1 GB per dataset.
- `TMD_distance.npy`: the full pairwise Tree Mover's Distance matrix, same shape and row order,
  from `scripts/calculate_distance.py` at its default settings.

In `datasets/TDC/`:

- `all_splitters_nearest_distances.csv`: for every test molecule of every dataset, splitter and
  fold, its 5 nearest training molecules, with the Tanimoto distance and the Tree Mover's Distance
  to each (8,379,990 rows). This is the table behind the paper's train-test distance figure.

## Processing

1. **Curation** (`standardization_pipeline` in `alinemol/preprocessing/standardizer.py`):
   - Parse each SMILES with RDKit; drop the ones that fail.
   - Normalize, reionize, keep the largest fragment (organic preferred), neutralize. Metal
     disconnection is off.
   - Convert to the canonical tautomer. Stereochemistry is kept.
   - Group by standardized SMILES. A group with conflicting labels is dropped entirely; a group
     with one label is reduced to one row.
   - No molecular weight, element or size filter is applied.
2. **Splits.** Eleven splitters, 10 folds each, requested test fraction 0.2 (0.14 for DataSAIL).
   The parameters are `PAPER_SPLITTER_CONFIGS` in `alinemol/splitters/splitting_configures.py`.
   Only the random and property-based splitters hit the requested size:

   | splitter | realised test fraction | distinct folds of 10 |
   |---|---|---|
   | `random` | 20 % | 10 |
   | `scaffold` | 17–26 % (AMES 5–23 %) | 10 |
   | `scaffold_generic` | 17–26 % (AMES 10–36 %) | 10 |
   | `molecular_weight`, `molecular_weight_reverse`, `molecular_logp` | 20 % | **1** |
   | `kmeans` | 6–33 % | 5–9 |
   | `max_dissimilarity` | 10–20 % | 10 |
   | `umap` | 12–29 % | 10 |
   | `hi` (Lo-Hi) | 18–20 % | **1** |
   | `datasail` | 14 % | 10; **1** on HIV and AMES |

3. **Training subset.** Models were not trained on the whole `train_<k>.csv`. The training
   scripts split it again, stratified, into 72 % training, 8 % validation and 20 % in-distribution
   test (`sklearn_stratified_random_split`, fixed seed 1234). `test_<k>.csv` is the
   out-of-distribution test set. The nearest-distance table uses the same 72 % subset.

## Known limits

- **Repeated folds are not independent.** The property-based splitters and Lo-Hi are
  deterministic, so their 10 folds are the same split 10 times. K-means
  repeats some folds on every dataset, and DataSAIL produced one split 10 times on HIV and AMES.
  Spread across folds for these cells understates the uncertainty.
- **Lo-Hi drops molecules.** Its train and test files together omit between 1 (HIV) and 158
  (CYP1A2) molecules per dataset. Every other splitter covers all molecules.
- **DataSAIL on AMES and HERG behaves like a random split** by train-test distance and by the
  SIMPD spatial statistic (`assets/exploratory/README.md`, figures 01–03).
- **HIV and CYP2D6 are not the full TDC sets.** Results on them are not comparable to benchmarks
  on the full sets, and the positive rate (28.5 % and 38.5 %) is not the natural one (3.5 % and
  19.1 %).

## Reproducibility boundary

- Curation is a function of the raw file and the RDKit version. The curated tables are frozen, so
  nothing needs to be re-derived.
- The splits are deposited as realised files, not as seeds. K-means, UMAP, Lo-Hi and DataSAIL
  depend on library numerics and solver behaviour, so re-running them need not return the same
  folds.
- Every file is pinned by SHA-256 in `provenance/paper-v1/datasets.sha256` (3,094 files, 16.2 GB;
  1,901 of them, 16.0 GB, belong to the paper grid). Check with `make verify-data` or
  `python scripts/data_freeze.py verify --full --set datasets`.
- The data exists as a single copy on one disk. There is no public archive yet.

## Licences and citation

- TDC lists the five CYP sets and HIV as CC BY 4.0. For AMES and hERG Karim it records no
  original licence ("Not Specified") and distributes them under CC BY 4.0.
- The code in this repository is MIT.
- If you use these data, cite the paper above, TDC (Huang et al., *NeurIPS Datasets and
  Benchmarks* 2021) and each original source:
  - Veith et al., *Nat. Biotechnol.* 27, 1050 (2009).
  - Wu et al., *Chem. Sci.* 9, 513 (2018), and the NCI DTP AIDS Antiviral Screen.
  - Xu et al., *J. Chem. Inf. Model.* 52, 2840 (2012).
  - Karim et al., *J. Cheminform.* 13, 60 (2021).
