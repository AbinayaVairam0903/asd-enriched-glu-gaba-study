# Glutamate- and GABA-Enriched Functional Connectivity in Autism Spectrum Disorder

Analysis and figure-generation code for the study *"Glutamate- and GABA-enriched functional connectivity in autism spectrum disorder."* Eight standalone Python scripts produce the statistical results, tables, and figures from ABIDE-I/II receptor-enriched (mGluR5, GABA-A) connectivity data. Scripts are numbered in manuscript order, and each figure file is named after its figure in the manuscript (`fig2`–`fig7`).

The scripts work on **pre-computed inputs only**. Preprocessing, REACT estimation, NeuroComBat harmonisation, and BrainSMASH surrogate generation are not included; place their outputs in `data/`.

## Requirements

- Python 3.12 or 3.13
- Packages: `numpy pandas scipy matplotlib patsy seaborn nibabel nilearn` (optional: `adjustText jinja2`)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`nilearn` downloads the fsaverage surface on first use of `03_sommot_network_regional_effects.py`, so internet access is needed the first time (it falls back to `fsaverage5` if needed).

## How to Run

1. Put the required input files in `data/` (see table below).
2. Run any script from the project root. Scripts are independent and can be run in any order.

```bash
python 01_cortical_interindividual_variability.py
python 02_cortical_network_level_differences.py
python 03_sommot_network_regional_effects.py
python 04_subcortical_mediation_fiq.py
python 05_subcortical_mediation_ados.py
python 06_glu_gaba_spatial_correspondence_brainsmash.py
python 07_glu_gaba_cross_cohort_bootstrap_validation.py
python 08_glu_gaba_cooks_distance_influence.py
```

Paths are resolved relative to each script, and outputs are written to `figs/` and `result/` (created automatically). No command-line arguments are needed.

### Inputs and outputs per script

| Script | Manuscript figure | Required input(s) in `data/` | Main output(s) |
|---|---|---|---|
| `01_cortical_interindividual_variability.py` | Figure 2 | `glu_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv`, `gaba_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv` | `figs/GLU/fig2a_glu_interindividual_variability_cv.pdf`, `figs/GABA/fig2b_gaba_interindividual_variability_cv.pdf`, `result/{GLU,GABA}/paper_style_cv_FD/*` |
| `02_cortical_network_level_differences.py` | Figure 3 | same two matched CSVs as above | `figs/GLU/fig3a_glu_network_permutation_violin.pdf`, `figs/GABA/fig3b_gaba_network_permutation_violin.pdf`, `result/{GLU,GABA}/ASD_vs_NT_*` |
| `03_sommot_network_regional_effects.py` | Figure 4 | `Network_level_ASD_effects.csv`, `SomMot_77ROI_ASD_Effects.csv`, `00_SomMot_77ROI_ASD_Effect_Maps.csv`, `05_PRIMARY_BrainSMASH_Spatial_Convergence.csv`, `02_SomMot_NIfTI_ROI_Matching.csv`, `Schaefer2018_400Parcels_7Networks_order_Tian_Subcortex_S4_MNI152NLin6Asym_2mm.nii` | `figs/fig4_sommot_glu_gaba_multipanel.pdf`, `result/fig4_sommot_roi_results.{csv,tex}`, `result/fig4_network_level_results.{csv,tex}` |
| `04_subcortical_mediation_fiq.py` | Figure 5 | `Mediation_{GLU_GLU,GABA_GABA,GLU_GABA,GABA_GLU}_Schaefer400_TianS4.csv` | `figs/fig5_mediation_path_diagrams_fiq.pdf` |
| `05_subcortical_mediation_ados.py` | Figure 6 | `Mediation_{GLU_GLU,GLU_GABA,GABA_GLU,GABA_GABA}_ADOS_Schaefer400_TianS4.csv` | `figs/fig6_mediation_forest_ados.pdf` |
| `06_glu_gaba_spatial_correspondence_brainsmash.py` | Figure 7a, 7b | `glu_gaba_brainsmash_results_schaefer400_tianS4_5000.csv` | `figs/fig7a_glu_gaba_spatial_correlation_bars.pdf`, `figs/fig7b_brainsmash_results_table.pdf` |
| `07_glu_gaba_cross_cohort_bootstrap_validation.py` | Figure 7c | `glu_gaba_cohort_replication_results_schaefer400_tianS4.csv`, `glu_gaba_bootstrap_ci_results_schaefer400_tianS4.csv` | `figs/fig7c_cross_cohort_bootstrap_forest.pdf` |
| `08_glu_gaba_cooks_distance_influence.py` | Figure 7d | `glu_gaba_influence_check_results_schaefer400_tianS4.csv` | `figs/fig7d_cooks_distance_influence_scatter.pdf` |

Figures 2 and 3 are generated separately for GLU (panel a) and GABA (panel b). Figure 7 is assembled from the four panels produced by scripts 06, 07 and 08.

### Optional settings

- **Mediation scripts:** set `MED_BASE` (input folder) and `MED_FIGS` (output folder) to override the defaults, e.g.
  `MED_BASE=/path/to/mediation python 04_subcortical_mediation_fiq.py`
  (the FIQ and ADOS mediation analyses use different input CSVs, so point `MED_BASE` to the matching folder for each script).
- **Motion column:** if the framewise-displacement column is not detected, set `FD_COLUMN_OVERRIDE = "<column_name>"` near the top of `01_cortical_interindividual_variability.py` or `02_cortical_network_level_differences.py`.
- **Analysis constants** (`N_PERM`, `N_BOOT`, `SEED`, `ALPHA`) are defined at the top of each script.

### Common errors

| Error | Fix |
|---|---|
| `FileNotFoundError` | Check the filename in `data/` matches the table above exactly. |
| `Could not identify FD column` | Set `FD_COLUMN_OVERRIDE` (see above). |
| `Input CSV for model '<model>' not found` | All four mediation CSVs must be in `data/` (or in `MED_BASE`). |
| `Missing required columns` | The input CSV does not match the expected format for that script. |

## Directory Structure

```
project/
├── data/                                                # all input files
├── figs/                                                # generated figures (created on run)
├── result/                                              # generated tables and summaries (created on run)
├── 01_cortical_interindividual_variability.py           # Figure 2
├── 02_cortical_network_level_differences.py             # Figure 3
├── 03_sommot_network_regional_effects.py                # Figure 4
├── 04_subcortical_mediation_fiq.py                      # Figure 5
├── 05_subcortical_mediation_ados.py                     # Figure 6
├── 06_glu_gaba_spatial_correspondence_brainsmash.py     # Figure 7a, 7b
├── 07_glu_gaba_cross_cohort_bootstrap_validation.py     # Figure 7c
├── 08_glu_gaba_cooks_distance_influence.py              # Figure 7d
├── requirements.txt
└── README.md
```

## Citation

If you use this code, please cite: *Glutamate- and GABA-enriched functional connectivity in autism spectrum disorder.* **[Authors, journal, year, DOI — to be added]**
