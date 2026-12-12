
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
brainsmash_automated_pipeline.py
================================

Analysis:
BrainSMASH-Based Spatial Correlation and Permutation Validation
of Glu-GABA Effects

Panels:
    A. Glu-GABA spatial correlation bars
       - Cortex and Subcortex
       - Mean, Age effect, Diagnosis effect

    B. BrainSMASH results table
       - Cortex and Subcortex
       - Mean, Age effect, Diagnosis effect
       - Real spatial correlation and spin-test p-value

Input:
    data/glu_gaba_brainsmash_results_schaefer400_tianS4_10000.csv

Outputs:
    figs/a_brainsmash_correlation_bars.pdf
    figs/b_brainsmash_results_table.pdf

Only PDF figures are generated.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import os
import sys
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle


# ============================================================
# 2. AUTOMATIC DIRECTORY SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figs")

os.makedirs(FIG_DIR, exist_ok=True)

INPUT_CSV = os.path.join(
    DATA_DIR,
    "glu_gaba_brainsmash_results_schaefer400_tianS4_5000.csv"
)

PDF_PANEL_A = os.path.join(
    FIG_DIR,
    "a_brainsmash_correlation_bars.pdf"
)

PDF_PANEL_B = os.path.join(
    FIG_DIR,
    "b_brainsmash_results_table.pdf"
)


# ============================================================
# 3. PLOT SETTINGS
# ============================================================

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,

    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,

    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": False,

    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",

    # Editable vector text in PDF
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 4. COLORS AND ANALYSIS SETTINGS
# ============================================================

BLUE = "#0072B2"
ORANGE = "#E69F00"

MAP_ORDER = [
    "Mean",
    "Age_beta",
    "DX_beta"
]

MAP_LABEL = {
    "Mean": "Group mean",
    "Age_beta": "Age effect (β)",
    "DX_beta": "Diagnosis effect (β)"
}

TICK = {
    "Mean": "Mean",
    "Age_beta": "Age β",
    "DX_beta": "Diagnosis β"
}

REGIONS = [
    "Cortex",
    "Subcortex"
]

REGION_COLORS = {
    "Cortex": BLUE,
    "Subcortex": ORANGE
}


# ============================================================
# 5. VALIDATION AND DATA LOADING
# ============================================================

def load_input_data():

    print("\n" + "=" * 65)
    print("BRAINSMASH GLU-GABA AUTOMATED ANALYSIS")
    print("=" * 65)

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(
            "\nInput CSV was not found.\n"
            f"Expected location:\n{INPUT_CSV}\n\n"
            "Please place the CSV file inside the data folder."
        )

    print("\n[1/4] Loading input CSV...")

    df = pd.read_csv(INPUT_CSV)

    # Clean column names
    df.columns = [str(c).strip() for c in df.columns]

    # Remove exact duplicate column labels
    df = df.loc[:, ~pd.Index(df.columns).duplicated(keep="first")]

    required_columns = [
        "Map_type",
        "Region_set",
        "real_r",
        "n_ROI",
        "p_spin"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns in input CSV:\n"
            f"{missing}\n\n"
            f"Available columns:\n{df.columns.tolist()}"
        )

    # Convert numerical columns safely
    for col in ["real_r", "n_ROI", "p_spin"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove whitespace from categorical fields
    df["Map_type"] = df["Map_type"].astype(str).str.strip()
    df["Region_set"] = df["Region_set"].astype(str).str.strip()

    # Check expected categories
    missing_maps = [
        m for m in MAP_ORDER
        if m not in df["Map_type"].unique()
    ]

    missing_regions = [
        r for r in REGIONS
        if r not in df["Region_set"].unique()
    ]

    if missing_maps or missing_regions:
        raise ValueError(
            "Input CSV does not contain all expected categories.\n"
            f"Missing map types: {missing_maps}\n"
            f"Missing regions: {missing_regions}"
        )

    # Check one row per map and region
    duplicates = df.duplicated(
        subset=["Map_type", "Region_set"],
        keep=False
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate Map_type and Region_set combinations found:\n"
            + df.loc[
                duplicates,
                ["Map_type", "Region_set"]
            ].to_string(index=False)
        )

    # Check all six combinations exist
    for map_type in MAP_ORDER:
        for region in REGIONS:

            subset = df[
                (df["Map_type"] == map_type) &
                (df["Region_set"] == region)
            ]

            if subset.empty:
                raise ValueError(
                    f"Missing result for {map_type} - {region}"
                )

            row = subset.iloc[0]

            if pd.isna(row["real_r"]):
                raise ValueError(
                    f"Missing real_r for {map_type} - {region}"
                )

            if pd.isna(row["p_spin"]):
                raise ValueError(
                    f"Missing p_spin for {map_type} - {region}"
                )

            if pd.isna(row["n_ROI"]):
                raise ValueError(
                    f"Missing n_ROI for {map_type} - {region}"
                )

    print(f"Input file: {INPUT_CSV}")
    print(f"Dataset shape: {df.shape}")
    print("Required columns validated successfully.")

    return df


# ============================================================
# 6. COMMON FIGURE SAVING FUNCTION
# ============================================================

def save_pdf(fig, output_path):

    fig.savefig(
        output_path,
        format="pdf",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved PDF: {output_path}")


# ============================================================
# 7. PANEL LABEL
# ============================================================

def panel_label(fig, label):

    fig.text(
        0.0,
        1.0,
        label,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="bottom"
    )


# ============================================================
# 8. PANEL A — GLU-GABA CORRELATION BARS
# ============================================================

def create_panel_a(df):

    print("\n[2/4] Generating Panel A: Correlation bars...")

    fig, ax = plt.subplots(figsize=(3.8, 3.4))

    width = 0.36
    x_positions = np.arange(len(MAP_ORDER))

    for k, region in enumerate(REGIONS):

        subset = (
            df[df["Region_set"] == region]
            .set_index("Map_type")
            .loc[MAP_ORDER]
        )

        positions = (
            x_positions + (k - 0.5) * width
        )

        ax.bar(
            positions,
            subset["real_r"].to_numpy(dtype=float),
            width=width,
            color=REGION_COLORS[region],
            label=region
        )

    # Reference line
    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    # X-axis
    ax.set_xticks(x_positions)

    ax.set_xticklabels([
        TICK[m] for m in MAP_ORDER
    ])

    # Y-axis
    ax.set_ylim(-0.6, 1.2)

    ax.set_ylabel(
        "Glu–GABA spatial correlation (r)"
    )

    # Legend
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=1,
        bbox_to_anchor=(0.0, 1.04)
    )

    fig.tight_layout()

    panel_label(fig, "a")

    save_pdf(fig, PDF_PANEL_A)


# ============================================================
# 9. PANEL B — BRAINSMASH RESULTS TABLE
# ============================================================

def create_panel_b(df):

    print("\n[3/4] Generating Panel B: BrainSMASH results table...")

    columns = [
        "Map",
        "Region",
        "n ROIs",
        "r",
        "p_spin"
    ]

    # Column positions
    cx = [
        0.00,
        0.36,
        0.58,
        0.76,
        0.93
    ]

    table_width = 1.06

    rows = [
        (map_type, region)
        for map_type in MAP_ORDER
        for region in REGIONS
    ]

    fig, ax = plt.subplots(figsize=(6.2, 2.9))

    ax.axis("off")

    ax.set_xlim(
        0,
        table_width + 0.02
    )

    ax.set_ylim(
        -len(rows) - 0.4,
        1.0
    )

    # Table headers
    for x, column in zip(cx, columns):

        ax.text(
            x + 0.01,
            0.35,
            column,
            fontweight="bold",
            fontsize=8,
            va="center"
        )

    # Header separator
    ax.plot(
        [0, table_width],
        [0, 0],
        color="black",
        linewidth=1.0
    )

    # Table rows
    for i, (map_type, region) in enumerate(rows):

        row = df[
            (df["Map_type"] == map_type) &
            (df["Region_set"] == region)
        ].iloc[0]

        y = -i - 0.5

        # Alternating row background
        if i % 2 == 0:

            ax.add_patch(
                Rectangle(
                    (0, y - 0.5),
                    table_width,
                    1.0,
                    color="#F5F5F5",
                    zorder=0,
                    linewidth=0
                )
            )

        p_value = float(row["p_spin"])

        significant = p_value < 0.05

        values = [
            MAP_LABEL[map_type],
            region,
            f"{int(row['n_ROI'])}",
            f"{row['real_r']:.3f}",
            f"{p_value:.4f}"
        ]

        for j, (x, value) in enumerate(zip(cx, values)):

            ax.text(
                x + 0.01,
                y,
                value,
                va="center",
                fontsize=8,
                fontweight=(
                    "bold" if significant and j >= 3
                    else "normal"
                ),
                color="black",
                zorder=2
            )

    # Bottom separator
    ax.plot(
        [0, table_width],
        [-len(rows), -len(rows)],
        color="black",
        linewidth=1.0
    )

    panel_label(fig, "b")

    save_pdf(fig, PDF_PANEL_B)


# ============================================================
# 10. MAIN AUTOMATED PIPELINE
# ============================================================

def main():

    try:

        # Load and validate data
        df = load_input_data()

        # Panel A
        create_panel_a(df)

        # Panel B
        create_panel_b(df)

        print("\n[4/4] Pipeline completed successfully.")

        print("\n" + "=" * 65)
        print("ALL ANALYSES COMPLETED SUCCESSFULLY")
        print("=" * 65)

        print("\nGenerated PDF figures:")

        print(f"1. {PDF_PANEL_A}")
        print(f"2. {PDF_PANEL_B}")

        print("\nOutput directory:")
        print(FIG_DIR)

        print("\nOnly PDF files were generated.")

    except Exception as error:

        print("\n" + "=" * 65)
        print("PIPELINE FAILED")
        print("=" * 65)

        print(f"\nError: {error}")

        raise


# ============================================================
# 11. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
