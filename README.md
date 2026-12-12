# Glutamate- and GABA-Enriched Functional Connectivity in Autism Spectrum Disorder

Analysis and figure-generation code for the study *"Glutamate- and GABA-enriched
functional connectivity in autism spectrum disorder."* This repository contains eight
self-contained Python scripts that produce the statistical results, result tables, and
publication figures reported in the manuscript.

> **Scope of this code.** These scripts operate on **pre-computed, tabular inputs**
> (subject-level ROI feature CSVs that are already site-harmonised and demographically
> matched, and precomputed effect/surrogate result CSVs). They do **not** perform
> rs-fMRI preprocessing, REACT connectivity estimation, NeuroComBat harmonisation, or
> BrainSMASH surrogate generation; those upstream steps are assumed to have already been
> run and their outputs placed in `data/`.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Scientific Background](#scientific-background)
- [Research Objectives](#research-objectives)
- [Project Architecture](#project-architecture)
- [Script Summary Table](#script-summary-table)
- [Description of the Eight Python Scripts](#description-of-the-eight-python-scripts)
- [Input Data and Required Files](#input-data-and-required-files)
- [Expected Output Files](#expected-output-files)
- [Directory Structure](#directory-structure)
- [Python and Package Requirements](#python-and-package-requirements)
- [Installation Instructions](#installation-instructions)
- [Configuration and File-Path Setup](#configuration-and-file-path-setup)
- [How to Run Each Script](#how-to-run-each-script)
- [Statistical Analysis and Methodology](#statistical-analysis-and-methodology)
- [Multiple-Comparison Correction (FDR)](#multiple-comparison-correction-fdr)
- [Permutation and Bootstrap Procedures](#permutation-and-bootstrap-procedures)
- [BrainSMASH Spatial Autocorrelation Analysis](#brainsmash-spatial-autocorrelation-analysis)
- [Reproducibility and Random Seed Information](#reproducibility-and-random-seed-information)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Citation and Acknowledgements](#citation-and-acknowledgements)
- [Items Requiring Confirmation](#items-requiring-confirmation)

---

## Project Overview

The project characterises glutamate- (mGluR5) and GABA- (GABA-A) **enriched functional
connectivity** differences between autistic (ASD) and non-autistic control (NT)
participants, using receptor-enriched functional connectivity (REACT) maps derived from
ABIDE-I and ABIDE-II resting-state fMRI. The eight scripts are organised into five analysis
themes (theme 5 groups the two mediation scripts, theme 6 groups the three robustness
scripts; the other three themes map to one script each):

1. **Inter-individual variability** of connectivity across participants.
   *(`hansen_variability_automated_analysis.py`)*
2. **Cortical network-level** ASD-vs-NT group comparisons across the seven Yeo networks.
   *(`cortical_permutation_analysis.py`)*
3. A **somatomotor network–focused** multi-panel figure and result tables.
   *(`ASD_SomMot_GLU_GABA_analysis.py`)*
4. **Cortical–subcortical mediation**, across four neurochemical model combinations
   (GLU→GLU, GLU→GABA, GABA→GLU, GABA→GABA): of **fluid intelligence (FIQ)**
   *(`mediation_pathdiagrams_pipeline.py`)* and, separately, of **ADOS Total** severity
   *(`Ados_Total_forest_plot_pipeline.py`)*.
5. **Spatial-validation and robustness** checks: BrainSMASH spatial correspondence
   *(`brainsmash_analysis.py`)*, independent-cohort replication with subject-level
   bootstrap *(`glu_gaba_cohort_replication_analysis.py`)*, and Cook's-distance /
   leave-one-ROI-out influence *(`glu_gaba_influence_analysis_analysis.py`)*.

The scripts are **independent**: each reads its own inputs and writes its own outputs.
They do not have to be run in any fixed sequence, and none of the eight produces the
inputs consumed by another.

---

## Scientific Background

Resting-state fMRI reveals widespread, heterogeneous functional-connectivity alterations
in ASD, reported as both increases and decreases across large-scale networks. The REACT
framework estimates functional connectivity "enriched" by the spatial distribution of a
neurotransmitter receptor system — here mGluR5 (glutamatergic) and GABA-A (GABAergic)
PET receptor-density templates — yielding individual-level glutamate- and GABA-enriched
connectivity maps. ROI features are extracted with the primary **Schaefer-400** (cortex)
and **Tian-S4** (subcortex) parcellations, harmonised across acquisition sites with
NeuroComBat, and demographically matched before analysis.

> Participant counts, QC thresholds (e.g. mean framewise displacement ≤ 0.20 mm), and the
> harmonisation/matching steps are described in the manuscript Methods and are applied
> **upstream** of this code. They are reflected in the matched input CSVs but are not
> performed by the scripts here.

---

## Research Objectives

- Quantify **inter-individual vs inter-regional variability** of glutamate- and
  GABA-enriched connectivity in cortex and subcortex.
- Test for **ASD-vs-NT group differences** at the cortical-network level using a
  residual-permutation framework.
- Examine the **somatomotor network** in regional detail, including glutamate–GABA
  spatial convergence and cortical-surface mapping.
- Test **cortical→subcortical mediation** pathways for both a continuous cognitive
  outcome (FIQ) and a clinical severity outcome (ADOS Total), across all four
  neurochemical model combinations.
- Establish the **robustness** of the glutamate–GABA spatial relationship through
  spatial-null validation, independent-cohort replication, subject-level bootstrap, and
  influence diagnostics.

---

## Project Architecture

Two functional roles are represented. Clearly distinguishing them matters for knowing
which inputs each script needs:

| Role | Reads | Scripts |
|------|-------|---------|
| **Statistical-analysis scripts** — fit models on subject-level data | Matched subject-level ROI CSVs (`glu_*` / `gaba_*`) | `hansen_variability_automated_analysis.py`, `cortical_permutation_analysis.py` |
| **Visualization / post-processing scripts** — render (and in some cases further analyse) precomputed results | Precomputed effect / surrogate / influence / mediation result CSVs (and one atlas NIfTI) | `ASD_SomMot_GLU_GABA_analysis.py`, `mediation_pathdiagrams_pipeline.py`, `Ados_Total_forest_plot_pipeline.py`, `brainsmash_analysis.py`, `glu_gaba_cohort_replication_analysis.py`, `glu_gaba_influence_analysis_analysis.py` |

> **Note on `glu_gaba_influence_analysis_analysis.py`.** This script sits between these
> two roles: it does not fit models on subject-level data, but it is not purely a
> renderer either — it computes Pearson correlations, OLS regression, 95% confidence
> intervals, and R² from the precomputed per-ROI effect values before plotting. It is
> therefore best described as **statistical post-processing and visualization**.

---

## Script Summary Table

| # | Script | Role | Primary input(s) | Major processing steps | Generated outputs |
|---|--------|------|------------------|------------------------|-------------------|
| 1 | `hansen_variability_automated_analysis.py` | Statistical | `glu_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv`, `gaba_cpac_…_matched.csv` | Covariate adjustment (Age+Sex+Site+FD) → inter-individual CV → inter-regional CV → 10,000-resample bootstrap → ASD-vs-NT Wilcoxon | `figs/{GLU,GABA}/Hansen_Variability_SchaeferTian_CV_FD.pdf`; multiple CSVs + `Analysis_Summary.txt` under `result/{GLU,GABA}/paper_style_cv_FD/` |
| 2 | `cortical_permutation_analysis.py` | Statistical | `glu_cpac_…_matched.csv`, `gaba_cpac_…_matched.csv` | Reduced/full OLS design matrices → Freedman–Lane residual permutation (2,000) per Yeo network → BH-FDR | `figs/{GLU,GABA}/ASD_vs_NT_Permutation_Violin_FreedmanLane.pdf`; results, significant-networks, null-distribution CSVs + summary `.txt` under `result/{GLU,GABA}/` |
| 3 | `ASD_SomMot_GLU_GABA_analysis.py` | Visualization | 5 SomMot/network effect CSVs + Schaefer-400/Tian-S4 atlas NIfTI | Build result tables → forest plot, 77-ROI caterpillar, GLU×GABA scatter, ROI-to-fsaverage surface maps | `figs/ASD_SomMot_GLU_GABA_Multipanel_Figure.pdf`; `result/Table1_*.{csv,tex}`, `result/Table2_*.{csv,tex}` |
| 4 | `mediation_pathdiagrams_pipeline.py` | Visualization | 4 `Mediation_*_Schaefer400_TianS4.csv` files | Concatenate 4 models → mean the raw-significant Cortical FC→Subcortical FC→FIQ pathways per model × group (NT vs ASD) → path diagrams (paths a, b, c′, indirect ab) | `figs/Fig2_Mediation_PathDiagrams.pdf` |
| 5 | `Ados_Total_forest_plot_pipeline.py` | Visualization | 4 `Mediation_*_ADOS_Schaefer400_TianS4.csv` files (ASD only) | Concatenate 4 models → keep raw-significant Cortical FC→Subcortical FC→ADOS Total pathways → forest plot of indirect effect (a×b) with 95% bootstrap CI, grouped by model and coloured by subcortical ROI | `figs/Fig_ADOS_Forest_SignificantPathways.pdf` |
| 6 | `brainsmash_analysis.py` | Visualization | `glu_gaba_brainsmash_results_schaefer400_tianS4_5000.csv` | Validate categories → correlation bars (Panel A) + BrainSMASH results table (Panel B) | `figs/a_brainsmash_correlation_bars.pdf`, `figs/b_brainsmash_results_table.pdf` |
| 7 | `glu_gaba_cohort_replication_analysis.py` | Visualization | `glu_gaba_cohort_replication_results_schaefer400_tianS4.csv`, `glu_gaba_bootstrap_ci_results_schaefer400_tianS4.csv` | Validate rows → forest plot of pooled bootstrap CI + ABIDE-I/II replication with BrainSMASH spatial p-values (`p_spin`) | `figs/c_replication_forest_plot.pdf` |
| 8 | `glu_gaba_influence_analysis_analysis.py` | Stat. post-proc. + visualization | `glu_gaba_influence_check_results_schaefer400_tianS4.csv` | Pearson r + OLS fit + 95% CI band (numpy/scipy) → scatter with Cook's-flagged ROIs | `figs/d_influence_scatter.pdf` |

Diagnosis coding is consistent across the statistical scripts: input `DX_GROUP = 1 → ASD`,
`DX_GROUP = 2 → NT`, standardised internally to `ASD = 1`, `NT = 0`. The two mediation
scripts instead receive `Group` already labelled `NT` / `ASD` in their input CSVs
(`mediation_pathdiagrams_pipeline.py` keeps both groups; `Ados_Total_forest_plot_pipeline.py`
is ASD-only, as ADOS Total is not scored for NT participants).

---

## Description of the Eight Python Scripts

### 1. `hansen_variability_automated_analysis.py` — Inter-individual variability *(statistical)*
Adjusts each cortical (Schaefer-400 aggregated to 7 Yeo networks) and subcortical
(Tian-S4, 7 bilateral regions) feature for `Age + Sex + Site + FD` (OLS via `patsy` +
`numpy`), then computes the inter-individual coefficient of variation (CV = SD / |mean|),
the inter-regional CV, and their ratio. A 10,000-resample bootstrap produces an empirical
p-value for "inter-regional > inter-individual," and an ASD-vs-NT paired **Wilcoxon** test
compares inter-individual CVs. Renders the Hansen-style 3×2 figure (within-NT, within-ASD,
between-group; cortex and subcortex columns). Processes GLU and GABA independently.
Key settings: `N_BOOT = 10000`, `SEED = 42`, `MEAN_FLOOR = 0.1`, `PCTL = 5`,
`GROUP_TEST = "wilcoxon"`, `ALPHA = 0.05`.

### 2. `cortical_permutation_analysis.py` — Cortical network group comparisons *(statistical)*
Fits a reduced model `Network ~ Age + C(Sex) + C(Site) + FD` and a full model adding
`Diagnosis`, using design matrices from `patsy` and OLS solved with `numpy`. The ASD
diagnosis effect per network is tested with a **Freedman–Lane residual permutation**
(`N_PERM = 2000`, `SEED = 42`), with parametric t-based inference reported alongside.
Networks: the 7 Yeo networks (`NET_Vis, NET_SomMot, NET_DorsAttn, NET_SalVentAttn,
NET_Limbic, NET_Cont, NET_Default`). Multiple comparisons corrected with **Benjamini–
Hochberg FDR** (`ALPHA = 0.05`). Produces the permutation violin plot and result/null/
summary files per tracer. `statsmodels` is **not** required.

### 3. `ASD_SomMot_GLU_GABA_analysis.py` — Somatomotor multi-panel figure *(visualization)*
Reads precomputed somatomotor and network effect tables and the parcellation atlas, then
assembles a four-panel figure: (a) network-level forest plot, (b) 77-ROI somatomotor
caterpillar, (c) GLU×GABA spatial-convergence scatter (Spearman ρ with BrainSMASH
two-sided p from the convergence CSV), and (d) ROI betas painted into the atlas volume and
projected to the **fsaverage6** surface via `nilearn` (falls back to `fsaverage5` if
needed). Also writes ROI-level (Table 1) and network-level (Table 2) result tables as CSV
and LaTeX. Header explicitly notes it **reads existing results** and does **not** re-run
statistical models or BrainSMASH. Optional `adjustText` (label placement) and `jinja2`
(LaTeX export) degrade gracefully if absent.

### 4. `mediation_pathdiagrams_pipeline.py` — Cortical–subcortical mediation of FIQ *(visualization)*
Loads four precomputed mediation-result CSVs — one per neurochemical model combination
(`GLU → GLU`, `GABA → GABA`, `GLU → GABA`, `GABA → GLU`) — each with the required columns
`Group, Significant, Path_a, Path_b, Path_c_prime, Indirect` (plus optional SE/p columns
for paths a, b, c′ and the indirect effect). It keeps the **raw-significant** pathways only
(no FDR correction) for each model × group (`HC` vs `ASD`, displayed as `NT` / `ASD`),
averages their paths a, b, c′, and the indirect effect ab, and renders **Figure 2**: a
4×2 grid of `Cortical FC → Subcortical FC → FIQ` path diagrams (rows = model, columns =
group), with solid arrows for significant paths (`P < 0.05`, `ALPHA = 0.05`) and dashed
arrows otherwise, and the pathway count (n) shown per panel. By default `NETWORK = None`
runs over all cortical parcels; setting it (e.g. `"YEO_2_SOMMOT"`) restricts the figure to
one network. The input folder defaults to `data/` but can be redirected with the
`MED_BASE` environment variable (`MED_FIGS` redirects the output folder), and output
format(s) are controlled by `OUTPUT_FORMATS` (PDF only by default). The mediation models
themselves are **precomputed upstream**; this script only visualises their results.

### 5. `Ados_Total_forest_plot_pipeline.py` — Cortical–subcortical mediation of ADOS Total *(visualization)*
Loads four precomputed mediation-result CSVs, ASD-only, named
`Mediation_*_ADOS_Schaefer400_TianS4.csv` (one per model combination), each with the
required columns `Cortical_X, Subcortical_M, Indirect, CI_low, CI_high, Significant` (plus
optional `p_a` / `p_b` path p-values). It keeps the **raw-significant** pathways only (no
FDR correction) and renders a **forest plot**: one row per significant
network→subcortical-mediator pathway, grouped by model (`GLU→GLU, GLU→GABA, GABA→GLU,
GABA→GABA`, labelled on the right in the model's colour), showing the indirect effect
(a×b) with its 95% bootstrap CI, coloured by subcortical ROI. A filled marker means both
paths a and b have `P < 0.05` (`ALPHA = 0.05`); a hollow marker means only the bootstrap CI
excludes 0. The input/output folders default to `data/` / `figs/` but can be redirected
with the `MED_BASE` / `MED_FIGS` environment variables, and output format(s) are
controlled by `OUTPUT_FORMATS` (PDF only by default). The mediation models themselves are
**precomputed upstream**; this script only visualises their results.

### 6. `brainsmash_analysis.py` — Spatial correspondence results *(visualization)*
Loads the BrainSMASH results CSV (required columns `Map_type, Region_set, real_r, n_ROI,
p_spin`; `Map_type ∈ {Mean, Age_beta, DX_beta}`, `Region_set ∈ {Cortex, Subcortex}`),
validates that all six map×region combinations exist, and renders two PDFs: Panel A, the
GLU–GABA spatial-correlation bars; and Panel B, the BrainSMASH results table.

### 7. `glu_gaba_cohort_replication_analysis.py` — Replication and bootstrap *(visualization)*
Loads a cohort-replication CSV (`Region_set, Cohort, real_r, p_spin`; cohorts `ABIDE_I`,
`ABIDE_II`) and a bootstrap-CI CSV (exactly one row with `mean_r, CI_low, CI_high`), and
renders a forest plot combining the pooled subject-level bootstrap estimate (mean r, 95%
CI) with the per-cohort spatial replications and their BrainSMASH spatial p-values (`p_spin`).

### 8. `glu_gaba_influence_analysis_analysis.py` — Influence diagnostics *(statistical post-processing and visualization)*
Loads the influence-check CSV (required columns `Region_set, DX_beta_GLU, DX_beta_GABA,
Cooks_flag, LOO_flag_2SD`), computes Pearson r and an OLS fit with a 95% confidence band
(numpy/scipy; `statsmodels` not required), and plots the GLU-vs-GABA diagnosis-effect
scatter for cortex and subcortex with **Cook's-distance** flagged ROIs highlighted
(`Cook's D > 4/n`). Requires at least `MINIMUM_ROIS = 3` valid ROIs per region.

---

## Input Data and Required Files

All inputs must be placed inside `data/`. Filenames below are taken verbatim from the
scripts.

**Subject-level matched ROI data** (statistical scripts 1–2):
```
data/glu_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv
data/gaba_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv
```
Required metadata columns (auto-detected from candidate names): diagnosis (`DX_GROUP`),
age (`AGE_AT_SCAN`), sex (`SEX`), site (`SITE_ID`), and mean FD (e.g. `func_mean_fd`),
plus the Schaefer `7Networks_*` ROI columns and Tian subcortical ROI columns.

**Precomputed result files** (visualization scripts 3–8):
```
data/Network_level_ASD_effects.csv                                   # script 3
data/SomMot_77ROI_ASD_Effects.csv                                    # script 3
data/00_SomMot_77ROI_ASD_Effect_Maps.csv                             # script 3
data/05_PRIMARY_BrainSMASH_Spatial_Convergence.csv                   # script 3
data/02_SomMot_NIfTI_ROI_Matching.csv                                # script 3
data/Schaefer2018_400Parcels_7Networks_order_Tian_Subcortex_S4_MNI152NLin6Asym_2mm.nii   # script 3 (atlas)
data/Mediation_GLU_GLU_Schaefer400_TianS4.csv                        # script 4
data/Mediation_GABA_GABA_Schaefer400_TianS4.csv                      # script 4
data/Mediation_GLU_GABA_Schaefer400_TianS4.csv                       # script 4
data/Mediation_GABA_GLU_Schaefer400_TianS4.csv                       # script 4
data/Mediation_GLU_GLU_ADOS_Schaefer400_TianS4.csv                   # script 5
data/Mediation_GLU_GABA_ADOS_Schaefer400_TianS4.csv                  # script 5
data/Mediation_GABA_GLU_ADOS_Schaefer400_TianS4.csv                  # script 5
data/Mediation_GABA_GABA_ADOS_Schaefer400_TianS4.csv                 # script 5
data/glu_gaba_brainsmash_results_schaefer400_tianS4_5000.csv         # script 6
data/glu_gaba_cohort_replication_results_schaefer400_tianS4.csv      # script 7
data/glu_gaba_bootstrap_ci_results_schaefer400_tianS4.csv            # script 7
data/glu_gaba_influence_check_results_schaefer400_tianS4.csv         # script 8
```

> **Input-folder override (scripts 4 and 5).** Both mediation scripts read their four
> `Mediation_*` CSVs from `data/` by default, but the folder can be changed with the
> `MED_BASE` environment variable (e.g.
> `MED_BASE=/path/to/mediation python mediation_pathdiagrams_pipeline.py`), and the output
> folder can be changed with `MED_FIGS`.

> **Filename note (script 6).** The required input file is
> `glu_gaba_brainsmash_results_schaefer400_tianS4_5000.csv`. The docstring and the
> `INPUT_CSV` constant in `brainsmash_analysis.py` both point to this exact filename.

---

## Expected Output Files

Each script creates `figs/` and/or `result/` relative to its own location.

**Script 1 — Hansen variability**
```
figs/{GLU,GABA}/Hansen_Variability_SchaeferTian_CV_FD.pdf
result/{GLU,GABA}/paper_style_cv_FD/Network_ROI_Mapping.csv
result/{GLU,GABA}/paper_style_cv_FD/Covariate_Adjustment_Summary.csv
result/{GLU,GABA}/paper_style_cv_FD/SubjectLevel_CovariateAdjusted_Values.csv
result/{GLU,GABA}/paper_style_cv_FD/Inter_individual_CV_per_region.csv
result/{GLU,GABA}/paper_style_cv_FD/Inter_regional_vs_inter_individual_summary.csv
result/{GLU,GABA}/paper_style_cv_FD/ASD_vs_NT_CV_comparison.csv
result/{GLU,GABA}/paper_style_cv_FD/Bootstrap_Null_Distributions.csv
result/{GLU,GABA}/paper_style_cv_FD/Analysis_Summary.txt
```

**Script 2 — Cortical permutation**
```
figs/{GLU,GABA}/ASD_vs_NT_Permutation_Violin_FreedmanLane.pdf
result/{GLU,GABA}/ASD_vs_NT_FreedmanLane_Results.csv
result/{GLU,GABA}/ASD_vs_NT_FDR_Significant_Networks.csv
result/{GLU,GABA}/ASD_vs_NT_Permutation_Null_Distributions.csv
result/{GLU,GABA}/ASD_vs_NT_Permutation_Analysis_Summary.txt
result/{GLU,GABA}/ASD_vs_NT_Network_ROI_Mapping.csv   # only if ROI aggregation is used
result/{GLU,GABA}/Failed_Networks.csv                 # only if a network fails
```

**Script 3 — Somatomotor**
```
figs/ASD_SomMot_GLU_GABA_Multipanel_Figure.pdf
result/Table1_SomMot_ROI_Results.csv
result/Table1_SomMot_ROI_Results.tex
result/Table2_Network_Level_Results.csv
result/Table2_Network_Level_Results.tex
```

**Scripts 4–8**
```
figs/Fig2_Mediation_PathDiagrams.pdf                     # script 4
figs/Fig_ADOS_Forest_SignificantPathways.pdf             # script 5
figs/a_brainsmash_correlation_bars.pdf                   # script 6
figs/b_brainsmash_results_table.pdf                      # script 6
figs/c_replication_forest_plot.pdf                       # script 7
figs/d_influence_scatter.pdf                             # script 8
```

All figures are vector PDFs with editable text (`pdf.fonttype = 42`).

---

## Directory Structure

```
project/
├── data/                                   # ALL inputs live here (see Input Data)
├── figs/                                   # generated figures (per-tracer subfolders where applicable)
├── result/                                 # generated tables and text summaries
├── hansen_variability_automated_analysis.py
├── cortical_permutation_analysis.py
├── ASD_SomMot_GLU_GABA_analysis.py
├── mediation_pathdiagrams_pipeline.py
├── Ados_Total_forest_plot_pipeline.py
├── brainsmash_analysis.py
├── glu_gaba_cohort_replication_analysis.py
├── glu_gaba_influence_analysis_analysis.py
├── requirements.txt
└── README.md
```

Each script defines `BASE_DIR` and derives the input and output paths required for its
workflow. Input files are read from `data/` by default, and generated figures and result
tables are saved in the appropriate `figs/` and `result/` directories. Not every script
generates result tables.

Paths are resolved relative to the script file, not the current working directory. Run
commands from the project root, or give the script's full or relative path when launching
from elsewhere. The two mediation scripts' input/output folders can be redirected with the
`MED_BASE` / `MED_FIGS` environment variables.

---

## Python and Package Requirements

- **Python 3.12 or 3.13** (verified on 3.13)
- Core (all 8 scripts): `numpy`, `pandas`, `matplotlib`
- `scipy` — scripts 1, 2, 3, 8 (not used by the two mediation scripts)
- `patsy` — scripts 1, 2
- `seaborn` — script 1
- `nibabel`, `nilearn` — script 3
- Optional: `adjustText`, `jinja2` — script 3 (label placement; LaTeX table export)

Scripts 1 and 2 implement OLS with `numpy`/`scipy`/`patsy` and explicitly note that
`statsmodels` is **not** required by any of the eight scripts in this folder.

---

## Installation Instructions

```bash
# 1. (Recommended) create and activate a virtual environment
py -3.13 -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# — or install directly —
pip install numpy pandas scipy matplotlib patsy seaborn nibabel nilearn adjustText jinja2
```

`nilearn` will download the fsaverage surface meshes on first use (script 3); an internet
connection is required the first time it runs. If `osf.io` can't be reached, the script
falls back to the built-in `fsaverage5` and still finishes.

---

## Configuration and File-Path Setup

No command-line arguments are used. Configuration is via module-level constants and the
`data/` folder:

- **Paths** are resolved automatically from each script's location; place inputs in `data/`.
- **`MED_BASE` / `MED_FIGS` environment variables** (scripts 4 and 5 only): override the
  mediation input / output folder; both default to `data/` and `figs/`.
- **FD column** auto-detection: scripts search a candidate list. Override with
  `FD_COLUMN_OVERRIDE = "<your_fd_column>"` near the top of scripts 1 and 2 if
  auto-detection picks the wrong column.
- **Diagnosis coding** is standardised internally (`1→ASD`, `2→NT`).
- **Analysis constants** (`N_PERM`, `N_BOOT`, `SEED`, `ALPHA`, thresholds) are defined at
  the top of each script and can be edited there.

---

## How to Run Each Script

Run the commands from the project root. Alternatively, when running from another
directory, provide the full or relative path to the Python script (e.g.
`python /path/to/project/brainsmash_analysis.py`):

```bash
# Statistical-analysis scripts (require the matched subject-level CSVs)
python hansen_variability_automated_analysis.py
python cortical_permutation_analysis.py

# Visualization / post-processing scripts (require precomputed result CSVs / atlas)
python ASD_SomMot_GLU_GABA_analysis.py
python mediation_pathdiagrams_pipeline.py
python Ados_Total_forest_plot_pipeline.py
python brainsmash_analysis.py
python glu_gaba_cohort_replication_analysis.py
python glu_gaba_influence_analysis_analysis.py
```

The scripts are independent and may be run in any order; each only needs its own inputs.

---

## Statistical Analysis and Methodology

- **Covariate adjustment** (scripts 1–2): `Region ~ Age + Sex + Site + FD`, with sex and
  site as categorical terms. In the Hansen script, adjusted values are defined as
  `residual + original region mean`. Diagnosis is **not** regressed out in the
  variability analysis.
- **Cortical network test** (script 2): Freedman–Lane residual permutation of the
  diagnosis effect under the reduced model, with parametric t-based β, SE, and 95% CI also
  reported.
- **Variability metrics**: inter-individual CV = SD / |mean| across participants;
  inter-regional CV = SD(region means) / |mean(region means)|.
- **Mediation** (scripts 4–5): paths a (Cortical FC → Subcortical FC), b (Subcortical
  FC → outcome, controlling for a), c′ (direct cortical → outcome effect), and the
  indirect effect a×b, with significance from raw p-values and/or a 95% bootstrap CI on
  the indirect effect — **no FDR correction** is applied in either mediation script, and
  both report only the raw-significant pathways. Script 4 uses FIQ as the outcome (NT and
  ASD groups); script 5 uses ADOS Total as the outcome (ASD only). The mediation models
  themselves are computed **upstream**; these scripts only filter, summarise, and
  visualise the precomputed results.
- **Spatial association** (scripts 3, 6–7): Spearman/Pearson correlations between GLU and
  GABA effect maps, with significance assessed by upstream BrainSMASH spatial-null tests
  (see the [BrainSMASH](#brainsmash-spatial-autocorrelation-analysis) section).

---

## Multiple-Comparison Correction (FDR)

**Benjamini–Hochberg FDR** correction at `α = 0.05` is applied in the **cortical
permutation analysis (script 2)** only. The other scripts either use different
statistical procedures, report raw-significant results by design, or visualize
previously calculated results.

- Script 2 implements BH-FDR directly in `numpy` across the successfully analysed networks.

Scripts 1, 3, 4, 5, 6, 7, and 8 do **not** apply FDR here: they report corrected
statistics that were computed upstream (e.g. the BrainSMASH spatial p-values), report
raw-significant pathways by design (the two mediation scripts, explicitly "NO FDR
correction" per their docstrings), and/or use non-FDR procedures (e.g. the Wilcoxon test
in script 1, or the Pearson/OLS diagnostics in script 8).

---

## Permutation and Bootstrap Procedures

- **Freedman–Lane permutation** (script 2): `N_PERM = 2000`, `SEED = 42`. Reduced-model
  residuals are permuted and added back to reduced-model fitted values; the two-sided
  permutation p-value is `(#|null β| ≥ |observed β|) + 1) / (N + 1)`.
- **Variability bootstrap** (script 1): `N_BOOT = 10000`, `SEED = 42`. Inter-individual
  CVs are resampled with replacement; the empirical p-value is the proportion of bootstrap
  means ≥ the inter-regional CV.
- **Mediation bootstrap CI** (script 5): visualised only — the 95% bootstrap CI on each
  pathway's indirect effect (a×b) is read directly from the ADOS mediation CSVs
  (`CI_low`, `CI_high`), computed upstream.
- **Subject-level bootstrap** (script 7): visualised only — the pooled mean r and 95% CI
  are read from `glu_gaba_bootstrap_ci_results_schaefer400_tianS4.csv` (computed upstream).

---

## BrainSMASH Spatial Autocorrelation Analysis

Map-to-map correlations between glutamate and GABA effect maps are tested against a
spatial-autocorrelation-preserving null generated with **BrainSMASH** (Burt et al., 2020).
BrainSMASH builds surrogate maps that reproduce the spatial autocorrelation of the observed
map, which guards against inflated significance arising from spatial smoothness. **All
BrainSMASH surrogate maps and spatial p-values are computed upstream**; the scripts here
only read and visualise the resulting statistics.

> **About the `p_spin` column.** The spatial-null method is BrainSMASH. The input CSVs
> store the resulting two-sided BrainSMASH spatial p-value in a column named `p_spin`,
> following the notation of the manuscript (§2.10.1, Equation 10):
>
> `p_spin = (1 + #{|r_null| ≥ |r_obs|}) / (N_null + 1)`
>
> `p_spin` is only the column label; these values are not produced by a spherical
> spin (rotation) test. Script 3 reads the same type of statistic from a column named
> `BrainSMASH_p_two_sided`.

- Script 6 renders the correlation bars and BrainSMASH results table from
  `glu_gaba_brainsmash_results_schaefer400_tianS4_5000.csv` (column `p_spin`).
- Script 7 reports the per-cohort BrainSMASH spatial p-values (`p_spin`) from the
  cohort-replication CSV.
- Script 3 annotates the somatomotor scatter with the Spearman ρ and the two-sided
  BrainSMASH p-value (`BrainSMASH_p_two_sided`) from
  `05_PRIMARY_BrainSMASH_Spatial_Convergence.csv`.

---

## Reproducibility and Random Seed Information

- Fixed random seed `SEED = 42` in both stochastic scripts (1 and 2).
- Permutations: 2,000 (script 2). Bootstrap resamples: 10,000 (script 1).
- Matplotlib is forced to the non-interactive `Agg` backend; PDFs use `pdf.fonttype = 42`
  for editable vector text.
- Deterministic given identical inputs, package versions, and seeds. Pin versions in
  `requirements.txt` for exact reproducibility.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `FileNotFoundError` for an input | File missing from `data/` or name mismatch | Confirm the exact filename (see [Input Data](#input-data-and-required-files)) and that the script's `INPUT_CSV`/`FILES` constant matches it |
| `Could not identify FD column` | FD column name not in candidate list | Set `FD_COLUMN_OVERRIDE` at the top of the script |
| Script 3 fails downloading `fsaverage6` | No internet on first `nilearn` run | Run once with connectivity; it falls back to `fsaverage5` if `fsaverage6` can't load |
| `LaTeX export skipped … install jinja2` | `jinja2` not installed | `pip install jinja2` (CSV tables are still written) |
| Unlabelled points in script 3 scatter | `adjustText` not installed | `pip install adjustText` (falls back to simple offset labels) |
| `Missing required columns` | Precomputed CSV lacks expected columns | Check the required-column list in the relevant script's validator |
| `Bootstrap CSV must contain exactly one result row` | Script 7 bootstrap CSV has ≠ 1 row | Provide a single pooled-estimate row |
| `Input CSV for model '<model>' not found` | One of the four `Mediation_*` CSVs is missing | Place all four model CSVs in `data/` (or set `MED_BASE`) for scripts 4 and 5 |
| `No significant pathways found` | Script 5's ADOS CSVs have no `Significant == True` rows | Confirm the upstream mediation run produced significant pathways, or check the `Significant` column coding |

---

## Limitations

- The scripts consume **precomputed, harmonised, matched** inputs; preprocessing, REACT
  estimation, NeuroComBat harmonisation, demographic matching, and BrainSMASH surrogate
  generation are **not** performed here and must be validated separately.
- Scripts 3–8 inherit any assumptions and corrections baked into their precomputed inputs.
- The two mediation scripts (4–5) report **raw, uncorrected** significance for individual
  pathways by design; this should be stated explicitly wherever those figures are used.
- Study-level limitations (sample composition, PET-template provenance, cross-cohort
  heterogeneity, etc.) are discussed in the manuscript, not enforced by this code.

---

## Citation and Acknowledgements

If you use this code, please cite the associated manuscript:

> *Glutamate- and GABA-enriched functional connectivity in autism spectrum disorder.*
> **[Authors — to be confirmed]**, **[Journal / Year / DOI — to be confirmed]**.

Data were derived from **ABIDE-I** and **ABIDE-II**. Methods build on the **REACT**
framework, the **Schaefer-400** and **Tian-S4** parcellations, **NeuroComBat**
harmonisation, and **BrainSMASH** spatial null models; please cite those tools and
datasets per their respective guidelines.

---

## Items Requiring Confirmation

The following could not be fully verified from the scripts alone and should be confirmed
before publishing:

1. **Provenance of inputs.** The matched subject-level CSVs and all precomputed result
   CSVs are assumed to come from upstream (not-included) pipelines. Confirm how/where they
   are generated so collaborators can reproduce them.
2. **Manuscript-level details** (author list, journal, DOI, exact participant counts, QC
   thresholds) are drawn from the manuscript, not the code; fill these in.
3. **Section mapping.** The grouping of scripts into analysis themes reflects their
   implementation; confirm it matches the final manuscript section numbering.
