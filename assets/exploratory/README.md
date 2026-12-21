# Exploratory figures

Figures made to understand the results better. **They are not part of the paper.**
Paper figures live in `assets/figures/` (frozen, see `provenance/README.md`); nothing here
is produced by, or overwritten by, the paper notebooks.

Conventions

- One numbered folder per figure, made by one script in `scripts/exploratory/` with the same number.
- Every script reads the frozen published data and writes only into its own folder here.
- Each folder holds PNG (300 dpi) and PDF versions plus a CSV of the plotted numbers.
- Shared names, order, colours and font sizes come from `scripts/exploratory/_style.py`.
- The look follows the paper figures (`notebooks/paper/01_figures.ipynb`): LaTeX text in Computer
  Modern, centred bold titles, bold axis and category labels at the paper's sizes, dashed grid,
  framed legends, `(a)`/`(b)` panel letters, `coolwarm` heatmaps with a colour bar, the Set2 palette.
- As in the paper, figures carry no explanatory text; how to read each one is written below.
- Splitters are coloured with Set2. It has 8 colours for 11 splitters, so UMAP, Lo-Hi and DataSAIL
  reuse the colours of Random, Scaffold and Scaffold generic, and are dashed in line plots. (The
  paper's own per-splitter box plot has 11 different colours because seaborn replaced Set2 with
  `husl` there; Set2 is used here by choice.)
- Add an entry below for each new figure: what it shows, what was learned, how to regenerate.

---

## 01 · Train-test distance per dataset

```bash
python scripts/exploratory/fig01_train_test_distance_per_dataset.py
```

**Question.** The paper shows the distance between test and training molecules for each
splitter with all eight datasets pooled (`assets/figures/distance_distribution`). Does a
splitter create the same shift on every dataset?

**Data and definition.** Unchanged from the paper: `datasets/TDC/all_splitters_nearest_distances.csv`.
For each out-of-distribution test molecule, the distance to each of its 5 nearest molecules
in the training set (the 72 % training subset), over all 10 folds. Only the pooling across
datasets is removed.

**How to read.** Boxes show the middle 50 % of values with a 5th–95th percentile line; dots are
the per-fold medians; the number at the right of each row is the median; the dashed line is the
random-split median of that dataset. Further right = test molecules are less like the training
set. Splitters are in the same order in every panel: random first, then by the median pooled over
all datasets. In `summary.png`, panel (a) is the median itself and panel (b) the increase over the
random split of the same dataset.

| File | Shows |
|---|---|
| [`tanimoto.png`](01_train_test_distance_per_dataset/tanimoto.png) | Tanimoto distance, one panel per dataset, shared axis |
| [`tmd.png`](01_train_test_distance_per_dataset/tmd.png) | Tree Mover's Distance, one panel per dataset, axis differs per panel |
| [`summary.png`](01_train_test_distance_per_dataset/summary.png) | Median Tanimoto distance for every dataset x splitter, and the increase over random |
| [`summary_stats.csv`](01_train_test_distance_per_dataset/summary_stats.csv) | Quantiles, fold-median range and counts behind all three |

![Tanimoto distance per dataset](01_train_test_distance_per_dataset/tanimoto.png)

![Summary grid](01_train_test_distance_per_dataset/summary.png)

**What it shows**

- **The baseline differs a lot between datasets.** A random split already gives a median
  Tanimoto distance of 0.68 on HIV but only 0.33 on HERG (0.52 on AMES, 0.59–0.64 on the
  five CYP sets). The same absolute distance therefore means different things per dataset.
- **The five CYP datasets behave almost identically.** Every splitter adds between +0.01
  and +0.12 over random, in nearly the same order. The pooled paper figure is dominated by
  this group (five of eight datasets).
- **HERG is where splitters matter most.** UMAP and Lo-Hi add +0.40 over random, K-means,
  max dissimilarity and molecular weight reverse about +0.35. Scaffold adds only +0.08.
- **HIV has little room.** Random is already at 0.68, so the strongest splitter (DataSAIL)
  adds +0.09.
- **DataSAIL on AMES and HERG is indistinguishable from random** (+0.00, same spread),
  while on the CYP sets and HIV it is among the most distant splits. This is the largest
  reversal hidden by pooling and is worth understanding before relying on those two cells.
  Related: the published DataSAIL splits for AMES and HIV contain one split repeated ten
  times (all ten test files are identical).
- **Some splitters have no fold-to-fold variation by construction** (molecular weight,
  molecular weight reverse, molecular logP, Lo-Hi: all ten fold medians coincide), while
  K-means and scaffold on AMES vary most between folds (fold medians span 0.15–0.20).
- **TMD ranks splitters differently from Tanimoto.** Molecular weight is by far the largest
  TMD shift on every dataset (TMD grows with molecule size), while molecular weight reverse
  adds little on most datasets (HERG is the exception).

**Caveats**

- Values are the 5 nearest neighbours pooled, not the single nearest neighbour, to match the paper.
- 11 of the 880 dataset x splitter x fold groups (CYP2C19 / CYP2C9, K-means / scaffold) are
  1–6 test molecules short, because those SMILES were not found in the standardized file.
- Test sets are not the same size for every splitter (DataSAIL was run with 14 %, others ~20 %).

---

## 02 · Train-test distance as cumulative distributions

```bash
python scripts/exploratory/fig02_train_test_distance_cdf.py
```

**Question.** Figure 01 reduces each distribution to a box. What do the whole distributions look
like, and where exactly do the splitters differ: everywhere, or only in the near-neighbour tail?

**Data and definition.** Identical to figure 01 (the paper's 5-nearest-training-molecule distances,
all folds), drawn as empirical CDFs.

**How to read.** Each curve is the fraction of test-to-train distances at or below the value on
the x-axis. A curve further to the right (lower) is a more distant split. The dotted line marks
the median. The random split is the thick curve.

| File | Shows |
|---|---|
| [`tanimoto_cdf.png`](02_train_test_distance_cdf/tanimoto_cdf.png) | Tanimoto distance, one panel per dataset, one curve per splitter |
| [`tmd_cdf.png`](02_train_test_distance_cdf/tmd_cdf.png) | Tree Mover's Distance, same layout, axis differs per panel |
| [`tanimoto_cdf_by_splitter.png`](02_train_test_distance_cdf/tanimoto_cdf_by_splitter.png) | The same Tanimoto curves regrouped: one panel per splitter, one curve per dataset |
| [`cdf_curves.csv`](02_train_test_distance_cdf/cdf_curves.csv) | The plotted curves (501 points each) |

![Tanimoto CDF per dataset](02_train_test_distance_cdf/tanimoto_cdf.png)

![Tanimoto CDF per splitter](02_train_test_distance_cdf/tanimoto_cdf_by_splitter.png)

**What it shows**

- **Splitters differ most in the near-neighbour tail.** On the CYP sets a random split leaves
  28-35 % of test-train distances below 0.5; K-means, max dissimilarity and molecular weight reverse
  cut that to 5-16 %, UMAP to 1-3 % and Lo-Hi to zero. The medians in figure 01 (differences of
  0.05-0.12) understate this.
- **Lo-Hi is a hard cut-off, by construction.** Its curve is flat at zero up to a distance of about 0.6
  on every dataset and then rises steeply: no test molecule has a close training neighbour. It is also
  the only splitter whose curves nearly coincide across all eight datasets (per-splitter view).
- **HERG has a large population of near-duplicates under a random split**: half of its test-train
  distances are below 0.33 and about 4 % are exactly 0. AMES shows a smaller version (about 2 % at 0).
  Scaffold-based and property-based splits on HERG remove only part of it.
- **DataSAIL on AMES and HERG lies exactly on the random curve**, over the whole range, not just at the
  median, while on the other six datasets it is clearly shifted. This confirms the anomaly noted in
  figure 01 is a property of the published splits and not of the summary statistic.
- **Molecular weight dominates TMD on every dataset**, while molecular weight reverse has the same
  median TMD as random on HIV and AMES and a much narrower spread: TMD follows molecule size.

**Caveats**

- Same as figure 01. The 5 distances of one test molecule are pooled, so they are not independent points.
- The TMD axis is cut at each dataset's 99.5th percentile.

---

## 03 · SIMPD spatial statistics

```bash
python scripts/exploratory/fig03_simpd_spatial_statistics.py              # replots from the CSVs
python scripts/exploratory/fig03_simpd_spatial_statistics.py --recompute  # about 5 minutes
```

**Question.** Figures 01 and 02 ask how far test molecules are from the training set. SIMPD
(Landrum et al., *J. Cheminform.* 2023) asks a different question: are test molecules closer to
*each other* than to the rest, i.e. is the test set a separate region of chemical space, as it is in
a real time split?

**Definition.** Over Tanimoto distance thresholds t = 0, 0.01, ..., 1:

- G(t): fraction of test molecules whose nearest *other test* molecule is within t.
- F(t): fraction of test molecules whose nearest molecule in a bootstrap sample is within t.
- The SIMPD number is ΣG − ΣF.

Computed with `alinemol.splitters.spatial_statistics` (tested to give the same numbers as
`splito.simpd.distance.modified_spatial_stats_dmat`) on the frozen `Jaccard_distance.npy`, for the
same train/test sets as figures 01 and 02, all 880 splits. Two variants are shown:

- **SIMPD default**: the bootstrap is drawn from train + test. About 63 % of test molecules then
  appear in the sample and match themselves at distance 0, so F starts near 0.63 and **every value
  is negative**. Only comparisons with the random split are meaningful.
- **Train-only variant**: the bootstrap is drawn from training molecules only. Zero is then
  meaningful: positive = test set sits apart, negative = test and train are interleaved.

**How to read.** In the dot figures, each dot is one fold, the black tick and the number at the
right are the median over folds, the dashed line is the random-split median and the solid line is
zero. The curve figures show G(t) − F(t) averaged over folds; the area between a curve and zero is
ΣG − ΣF. In `summary.png`, panel (a) is the SIMPD default and panel (b) the train-only variant,
each with its own colour scale.

| File | Shows |
|---|---|
| [`sum_g_minus_f.png`](03_simpd_spatial_statistics/sum_g_minus_f.png) | ΣG − ΣF per dataset, splitter and fold, SIMPD default |
| [`sum_g_minus_f_train_only.png`](03_simpd_spatial_statistics/sum_g_minus_f_train_only.png) | The same, train-only variant |
| [`g_minus_f_curves.png`](03_simpd_spatial_statistics/g_minus_f_curves.png) | The curve G(t) − F(t) behind the number, SIMPD default |
| [`g_minus_f_curves_train_only.png`](03_simpd_spatial_statistics/g_minus_f_curves_train_only.png) | The same, train-only variant |
| [`summary.png`](03_simpd_spatial_statistics/summary.png) | Median over folds for every dataset x splitter, both variants |
| [`spatial_stats.csv`](03_simpd_spatial_statistics/spatial_stats.csv), [`curves.csv`](03_simpd_spatial_statistics/curves.csv) | Per-fold numbers (both variants) and fold-averaged G and F curves |

![SIMPD number, train-only variant](03_simpd_spatial_statistics/sum_g_minus_f_train_only.png)

![Summary grid](03_simpd_spatial_statistics/summary.png)

**What it shows**

- **Random splits are slightly negative on every dataset** (−3.7 to −5.8, train-only variant) and
  nearly identical across folds: test and training molecules are fully interleaved.
- **Every other splitter makes the test set a separate region, by very different amounts.** On the
  CYP sets (train-only variant): scaffold +3 to +6, scaffold generic +5 to +7, molecular weight
  reverse and logP +7 to +12, molecular weight +12 to +16, K-means +11 to +24, DataSAIL +15 to +20,
  UMAP +17 to +30, Lo-Hi +29 to +45, max dissimilarity +37 to +44.
- **Scaffold splits barely separate test from train** by this measure: on the CYP sets and HIV they
  are the closest of all splitters to random.
- **The ranking differs from figures 01 and 02.** Max dissimilarity is the most "apart" split on the
  CYP sets here, but only mid-ranked by train-test distance; DataSAIL is among the most distant
  there, but mid-ranked here. Distance to the training set and compactness of the test set are
  different properties of a split.
- **Max dissimilarity on HIV (+16) and UMAP and Lo-Hi on HERG (+50, +53)** stand out against the
  same splitters elsewhere.
- **DataSAIL on AMES and HERG is at or below random** (−9.3 and −7.8), the same anomaly as in
  figures 01 and 02, now with a third, independent measure.
- **The two variants mostly agree on order but not everywhere**: with the SIMPD default, molecular
  weight reverse is close to random on the CYP sets and HIV (−33 against −36), while the train-only
  variant puts it at +6 to +10, clearly away from random (−4).

**Caveats**

- The SIMPD default mixes two things: how separate the test set is, and the fixed self-match
  effect. Use the train-only variant when the sign matters.
- The values depend on test-set size and on the dataset; compare within a dataset.
- The bootstrap uses a fixed seed (19, as in splito). Random-split values vary by under 2 units
  across folds, which gives a sense of the noise.
- This uses the 72 % training subset, as the paper's distance figure does, not the full train file.
- For reference, the SIMPD paper tunes its splits towards the ΣG − ΣF values seen in real time
  splits; those reference values are not reproduced here and I have not compared against them.
