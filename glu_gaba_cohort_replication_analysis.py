
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
glu_gaba_cohort_replication_pipeline.py
=======================================

Analysis:
Cohort Replication and Bootstrap Confidence Interval
Validation of Glu-GABA Spatial Correlations

Panel C:
    - Pooled sample bootstrap correlation with 95% CI
    - ABIDE-I cohort replication
    - ABIDE-II cohort replication
    - Cortex and Subcortex results
    - BrainSMASH spin-test p-values

Input:
    data/glu_gaba_cohort_replication_results_schaefer400_tianS4.csv
    data/glu_gaba_bootstrap_ci_results_schaefer400_tianS4.csv

Output:
    figs/c_replication_forest_plot.pdf

Only PDF output is generated.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D


# ============================================================
# 2. AUTOMATIC DIRECTORY SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figs")

os.makedirs(FIG_DIR, exist_ok=True)

INPUT_COHORT_CSV = os.path.join(
    DATA_DIR,
    "glu_gaba_cohort_replication_results_schaefer400_tianS4.csv"
)

INPUT_BOOT_CSV = os.path.join(
    DATA_DIR,
    "glu_gaba_bootstrap_ci_results_schaefer400_tianS4.csv"
)

OUTPUT_PDF = os.path.join(
    FIG_DIR,
    "c_replication_forest_plot.pdf"
)


# ============================================================
# 3. PUBLICATION PLOT SETTINGS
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

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 4. ANALYSIS SETTINGS
# ============================================================

BLUE = "#0072B2"
GREEN = "#009E73"
GREY = "#8C8C8C"

COHORTS = [
    "ABIDE_I",
    "ABIDE_II"
]

COHORT_LABEL = {
    "ABIDE_I": "ABIDE-I",
    "ABIDE_II": "ABIDE-II"
}

COHORT_COLOR = {
    "ABIDE_I": BLUE,
    "ABIDE_II": GREEN
}

REGIONS = [
    "Cortex",
    "Subcortex"
]

BOOT_LABEL = "All ROIs (cortex + subcortex)"

PSP = r"$p_{\mathrm{spin}}$"


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def read_csv_clean(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Input file not found:\n{path}"
        )

    df = pd.read_csv(path)

    # Clean column labels
    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    # Remove exact duplicate column labels
    df = df.loc[
        :,
        ~pd.Index(df.columns).duplicated(keep="first")
    ]

    return df


def check_columns(df, required, filename):

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"\nMissing columns in {filename}:\n"
            f"{missing}\n"
            f"Available columns:\n{df.columns.tolist()}"
        )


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


def fmt_p(p):

    if p < 0.001:
        return f"{PSP} < 0.001"

    return f"{PSP} = {p:.3f}"


def validate_probability(p, name):

    if not np.isfinite(p) or p < 0 or p > 1:
        raise ValueError(
            f"Invalid probability value for {name}: {p}"
        )


# ============================================================
# 6. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_data():

    print("\n" + "=" * 65)
    print("GLU-GABA COHORT REPLICATION PIPELINE")
    print("=" * 65)

    print("\n[1/4] Loading input files...")

    cohort = read_csv_clean(INPUT_COHORT_CSV)
    bootstrap = read_csv_clean(INPUT_BOOT_CSV)

    # Cohort CSV columns
    check_columns(
        cohort,
        [
            "Region_set",
            "Cohort",
            "real_r",
            "p_spin"
        ],
        os.path.basename(INPUT_COHORT_CSV)
    )

    # Bootstrap CSV columns
    check_columns(
        bootstrap,
        [
            "mean_r",
            "CI_low",
            "CI_high"
        ],
        os.path.basename(INPUT_BOOT_CSV)
    )

    if len(bootstrap) != 1:
        raise ValueError(
            "Bootstrap CSV must contain exactly one result row "
            "for the pooled sample."
        )

    # Clean categorical variables
    cohort["Region_set"] = (
        cohort["Region_set"].astype(str).str.strip()
    )

    cohort["Cohort"] = (
        cohort["Cohort"].astype(str).str.strip()
    )

    # Numeric conversion
    for col in ["real_r", "p_spin"]:
        cohort[col] = pd.to_numeric(
            cohort[col],
            errors="coerce"
        )

    for col in ["mean_r", "CI_low", "CI_high"]:
        bootstrap[col] = pd.to_numeric(
            bootstrap[col],
            errors="coerce"
        )

    # Validate cohort combinations
    duplicate_mask = cohort.duplicated(
        subset=["Region_set", "Cohort"],
        keep=False
    )

    if duplicate_mask.any():
        raise ValueError(
            "Duplicate region/cohort combinations found:\n"
            + cohort.loc[
                duplicate_mask,
                ["Region_set", "Cohort"]
            ].to_string(index=False)
        )

    for region in REGIONS:

        for cohort_name in COHORTS:

            subset = cohort[
                (cohort["Region_set"] == region) &
                (cohort["Cohort"] == cohort_name)
            ]

            if len(subset) != 1:
                raise ValueError(
                    f"Expected exactly one result for "
                    f"{region} - {cohort_name}; "
                    f"found {len(subset)}."
                )

            row = subset.iloc[0]

            if not np.isfinite(row["real_r"]):
                raise ValueError(
                    f"Invalid real_r for {region} - {cohort_name}"
                )

            validate_probability(
                row["p_spin"],
                f"{region} - {cohort_name}"
            )

    # Validate bootstrap results
    b = bootstrap.iloc[0]

    for col in ["mean_r", "CI_low", "CI_high"]:

        if not np.isfinite(b[col]):
            raise ValueError(
                f"Invalid bootstrap value: {col}"
            )

    if b["CI_low"] > b["CI_high"]:
        raise ValueError(
            "Bootstrap CI_low is greater than CI_high."
        )

    if not (
        b["CI_low"] <= b["mean_r"] <= b["CI_high"]
    ):
        print(
            "WARNING: Bootstrap mean is outside the reported "
            "confidence interval. Please verify the input CSV."
        )

    print(f"Cohort results shape: {cohort.shape}")
    print(f"Bootstrap results shape: {bootstrap.shape}")

    print("All required columns and results validated.")

    return cohort, b


# ============================================================
# 7. PANEL C — COHORT REPLICATION + BOOTSTRAP FOREST PLOT
# ============================================================

def create_panel_c(cohort_df, bootstrap_row):

    print(
        "\n[2/4] Generating Panel C: "
        "Cohort replication forest plot..."
    )

    b = bootstrap_row

    # Row layout, top to bottom
    layout = [
        ("hdr", "Pooled sample"),
        ("boot", BOOT_LABEL),
        ("gap", ""),

        ("hdr", "Cortex"),
        ("coh", ("Cortex", "ABIDE_I")),
        ("coh", ("Cortex", "ABIDE_II")),
        ("gap", ""),

        ("hdr", "Subcortex"),
        ("coh", ("Subcortex", "ABIDE_I")),
        ("coh", ("Subcortex", "ABIDE_II"))
    ]

    y_positions = np.arange(len(layout))[::-1]

    fig, ax = plt.subplots(figsize=(6.6, 3.7))

    fig.subplots_adjust(
        left=0.30,
        right=0.70,
        bottom=0.12,
        top=0.88
    )

    # Reference line at zero
    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlim(-0.6, 1.0)

    ax.set_ylim(
        -0.7,
        len(layout) - 0.3
    )

    # Negative correlation background
    ax.axvspan(
        -0.6,
        0,
        color="#F5F5F5",
        zorder=0,
        linewidth=0
    )

    # --------------------------------------------------------
    # Draw rows
    # --------------------------------------------------------

    for yi, (kind, value) in zip(y_positions, layout):

        # Section headers
        if kind == "hdr":

            ax.text(
                -0.02,
                yi,
                value,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontweight="bold",
                fontsize=8.5
            )

        # Pooled bootstrap estimate
        elif kind == "boot":

            ax.hlines(
                yi,
                b["CI_low"],
                b["CI_high"],
                color="black",
                linewidth=2.2
            )

            ax.vlines(
                [b["CI_low"], b["CI_high"]],
                yi - 0.18,
                yi + 0.18,
                color="black",
                linewidth=1.5
            )

            ax.scatter(
                b["mean_r"],
                yi,
                marker="D",
                s=70,
                color="black",
                zorder=3
            )

            ax.text(
                -0.02,
                yi,
                "Bootstrap mean, 95% CI\n" + value,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7
            )

            ax.text(
                1.04,
                yi,
                (
                    f"r = {b['mean_r']:.2f}  "
                    f"[{b['CI_low']:.2f}, "
                    f"{b['CI_high']:.2f}]"
                ),
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=7.5
            )

        # Cohort replication estimates
        elif kind == "coh":

            region, cohort_name = value

            d = cohort_df[
                (cohort_df["Region_set"] == region) &
                (cohort_df["Cohort"] == cohort_name)
            ].iloc[0]

            r_value = float(d["real_r"])
            p_value = float(d["p_spin"])

            significant = p_value < 0.05

            color = COHORT_COLOR[cohort_name]

            # Filled marker for p < 0.05;
            # hollow marker otherwise.
            ax.scatter(
                r_value,
                yi,
                s=80,
                color=color if significant else "white",
                edgecolor=color,
                linewidth=1.8,
                zorder=3
            )

            # Cohort label
            ax.text(
                -0.02,
                yi,
                COHORT_LABEL[cohort_name],
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8
            )

            # Estimate and p-value
            ax.text(
                1.04,
                yi,
                f"r = {r_value:.2f}   {fmt_p(p_value)}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=7.5,
                fontweight=(
                    "bold" if significant else "normal"
                )
            )

    # --------------------------------------------------------
    # Axis formatting
    # --------------------------------------------------------

    ax.set_yticks([])

    ax.spines["left"].set_visible(False)

    ax.set_xlabel(
        "Glu–GABA DX-β correlation (r)"
    )

    ax.text(
        1.04,
        len(layout) - 0.45,
        "Estimate",
        transform=ax.get_yaxis_transform(),
        fontweight="bold",
        fontsize=8.5
    )

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=BLUE,
            label="ABIDE-I"
        ),

        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=GREEN,
            label="ABIDE-II"
        ),

        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=GREY,
            markeredgewidth=1.6,
            label=f"{PSP} ≥ 0.05"
        )
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.55, 1.0)
    )

    panel_label(fig, "c")

    # Save PDF only
    fig.savefig(
        OUTPUT_PDF,
        format="pdf",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved PDF: {OUTPUT_PDF}")


# ============================================================
# 8. MAIN PIPELINE
# ============================================================

def main():

    try:

        # Load input files
        cohort_df, bootstrap_row = load_data()

        # Generate Panel C
        create_panel_c(
            cohort_df,
            bootstrap_row
        )

        print("\n[3/4] Output validation...")

        if not os.path.exists(OUTPUT_PDF):
            raise RuntimeError(
                "PDF output was not generated."
            )

        file_size = os.path.getsize(OUTPUT_PDF)

        if file_size == 0:
            raise RuntimeError(
                "Generated PDF is empty."
            )

        print(
            f"PDF file size: {file_size / 1024:.2f} KB"
        )

        print("\n[4/4] Pipeline completed successfully.")

        print("\n" + "=" * 65)
        print("COHORT REPLICATION ANALYSIS COMPLETED")
        print("=" * 65)

        print("\nGenerated output:")
        print(OUTPUT_PDF)

        print("\nOutput format: PDF only")

    except Exception as error:

        print("\n" + "=" * 65)
        print("PIPELINE FAILED")
        print("=" * 65)

        print(f"\nError: {error}")

        raise


# ============================================================
# 9. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
