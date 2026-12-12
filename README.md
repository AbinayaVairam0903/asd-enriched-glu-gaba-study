# Glutamate- and GABA-Enriched Functional Connectivity in Autism Spectrum Disorder

This repository contains Python scripts used to generate the statistical results and figures presented in the manuscript (Figures 2–7).


## Environment Setup

**Requirements:** Python 3.12 or 3.13

Create and activate a virtual environment:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Folder Structure

```text
project/
│
├── data/                         # Input data files
├── figs/                         # Generated figures
├── result/                       # Generated statistical results and tables
│
├── 01_cortical_interindividual_variability.py
├── 02_cortical_network_level_differences.py
├── 03_sommot_network_regional_effects.py
├── 04_subcortical_mediation_fiq.py
├── 05_subcortical_mediation_ados.py
├── 06_glu_gaba_spatial_correspondence_brainsmash.py
├── 07_glu_gaba_cross_cohort_bootstrap_validation.py
├── 08_glu_gaba_cooks_distance_influence.py
│
├── requirements.txt
└── README.md
```

## How to Run

Run the scripts individually from the project root directory:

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

Each script can be run independently, provided the corresponding input files are available in `data/`.

The generated figures are saved in `figs/`, and statistical results and tables are saved in `result/`. These directories are created automatically.


## Citation

If you use this code, please cite the associated study:

*Glutamate- and GABA-Enriched Functional Connectivity in Autism Spectrum Disorder.*

[Authors, journal, year, DOI — to be added]
