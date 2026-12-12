
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
glu_gaba_influence_analysis_pipeline.py
=======================================

ANALYSIS:
Glu-GABA Diagnosis-Effect Association and Influence
Analysis Using Cook's Distance

PANEL D:
    1. Glutamate vs GABA diagnosis-effect scatter plot
    2. Cortex and Subcortex ROI distributions
    3. Region-specific Pearson correlations
    4. Ordinary least-squares regression lines
    5. 95% confidence intervals for fitted mean
    6. Cook's-distance flagged ROI highlighting

INPUT:
    data/
        glu_gaba_influence_check_results_schaefer400_tianS4.csv

OUTPUT:
    figs/
        d_influence_scatter.pdf

Only PDF output is generated.

Dependencies:
    numpy
    pandas
    matplotlib
    scipy

NOTE:
    statsmodels is NOT required.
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

from scipy.stats import t


# ============================================================
# 2. AUTOMATIC DIRECTORY SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figs")

os.makedirs(FIG_DIR, exist_ok=True)

INPUT_CSV = os.path.join(
    DATA_DIR,
    "glu_gaba_influence_check_results_schaefer400_tianS4.csv"
)

OUTPUT_PDF = os.path.join(
    FIG_DIR,
    "d_influence_scatter.pdf"
)


# ============================================================
# 3. PUBLICATION PLOT SETTINGS
# ============================================================

mpl.rcParams.update({

    "font.family": "sans-serif",

    "font.sans-serif": [
        "Arial",
        "Helvetica",
        "DejaVu Sans"
    ],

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

    # Editable PDF text
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

})


# ============================================================
# 4. ANALYSIS SETTINGS
# ============================================================

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREY = "#8C8C8C"

REGIONS = [
    "Cortex",
    "Subcortex"
]

REGION_COLORS = {
    "Cortex": BLUE,
    "Subcortex": ORANGE
}

MINIMUM_ROIS = 3


# ============================================================
# 5. INPUT CSV LOADING
# ============================================================

def read_input_csv(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            "\nInput CSV not found.\n"
            f"Expected location:\n{path}\n\n"
            "Please place the CSV file inside the data folder."
        )

    df = pd.read_csv(path)

    # Clean column names
    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    # Remove exact duplicate column names
    df = df.loc[
        :,
        ~pd.Index(df.columns).duplicated(keep="first")
    ]

    return df


# ============================================================
# 6. COLUMN VALIDATION
# ============================================================

def check_required_columns(df):

    required_columns = [

        "Region_set",

        "DX_beta_GLU",

        "DX_beta_GABA",

        "Cooks_flag",

        "LOO_flag_2SD"

    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            "\nMissing required columns:\n"
            f"{missing}\n\n"
            f"Available columns:\n{df.columns.tolist()}"
        )


# ============================================================
# 7. BOOLEAN FLAG CONVERSION
# ============================================================

def convert_flag(series):

    """
    Convert boolean, numeric, or string flags
    into True/False values.
    """

    if pd.api.types.is_bool_dtype(series):

        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):

        return series.fillna(0).eq(1)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin([
            "true",
            "1",
            "1.0",
            "yes"
        ])
    )


# ============================================================
# 8. PANEL LABEL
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
# 9. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\n" + "=" * 65)

    print("GLU-GABA INFLUENCE ANALYSIS PIPELINE")

    print("=" * 65)

    print("\n[1/4] Loading input CSV...")

    df = read_input_csv(INPUT_CSV)

    check_required_columns(df)

    # Clean region names
    df["Region_set"] = (
        df["Region_set"]
        .astype(str)
        .str.strip()
    )

    # Convert effect values to numeric
    for col in [
        "DX_beta_GLU",
        "DX_beta_GABA"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Convert flags
    df["Cooks_flag"] = convert_flag(
        df["Cooks_flag"]
    )

    df["LOO_flag_2SD"] = convert_flag(
        df["LOO_flag_2SD"]
    )

    # Check expected regions
    unexpected = sorted(
        set(df["Region_set"].unique()) - set(REGIONS)
    )

    if unexpected:

        print(
            "\nWARNING: Unexpected region labels "
            f"will be excluded: {unexpected}"
        )

    df = df[
        df["Region_set"].isin(REGIONS)
    ].copy()

    if df.empty:

        raise ValueError(
            "No valid Cortex or Subcortex rows found."
        )

    print(f"\nInput dataset shape: {df.shape}")

    for region in REGIONS:

        n = (
            df["Region_set"] == region
        ).sum()

        print(f"{region}: {n} input ROIs")

    print("\nRequired columns validated successfully.")

    return df


# ============================================================
# 10. OLS REGRESSION USING NUMPY AND SCIPY
# ============================================================

def calculate_ols_ci(x, y, n_grid=100):

    """
    Ordinary least-squares regression with intercept.

    Calculates:
        - Slope
        - Intercept
        - Predicted mean
        - 95% confidence interval for fitted mean
        - R-squared

    This reproduces the OLS mean confidence interval
    used by statsmodels get_prediction().summary_frame().
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)

    if n != len(y):

        raise ValueError(
            "X and Y have different observation counts."
        )

    if n < 3:

        raise ValueError(
            "At least 3 observations are required for OLS."
        )

    x_mean = np.mean(x)
    y_mean = np.mean(y)

    # Sum of squared deviations
    Sxx = np.sum(
        (x - x_mean) ** 2
    )

    Syy = np.sum(
        (y - y_mean) ** 2
    )

    if Sxx <= 0:

        raise ValueError(
            "GLU effect values have no variation."
        )

    if Syy <= 0:

        raise ValueError(
            "GABA effect values have no variation."
        )

    # OLS slope
    slope = (
        np.sum(
            (x - x_mean) * (y - y_mean)
        ) / Sxx
    )

    # OLS intercept
    intercept = (
        y_mean - slope * x_mean
    )

    # Fitted values
    fitted = (
        intercept + slope * x
    )

    # Residuals
    residuals = y - fitted

    # Residual degrees of freedom
    df_residual = n - 2

    # Residual variance
    SSE = np.sum(
        residuals ** 2
    )

    MSE = SSE / df_residual

    # Prediction grid
    xs = np.linspace(
        np.min(x),
        np.max(x),
        n_grid
    )

    # Predicted mean
    predicted_mean = (
        intercept + slope * xs
    )

    # Standard error of fitted mean
    SE_mean = np.sqrt(
        MSE * (
            1.0 / n +
            ((xs - x_mean) ** 2 / Sxx)
        )
    )

    # Two-sided 95% t critical value
    t_critical = t.ppf(
        0.975,
        df_residual
    )

    # Confidence interval
    CI_lower = (
        predicted_mean -
        t_critical * SE_mean
    )

    CI_upper = (
        predicted_mean +
        t_critical * SE_mean
    )

    # R-squared
    R_squared = (
        1.0 - SSE / Syy
    )

    return {

        "slope": slope,

        "intercept": intercept,

        "xs": xs,

        "predicted_mean": predicted_mean,

        "CI_lower": CI_lower,

        "CI_upper": CI_upper,

        "R_squared": R_squared,

        "residuals": residuals,

        "df_residual": df_residual

    }


# ============================================================
# 11. PANEL D — GLU VS GABA DX-BETA SCATTER
# ============================================================

def create_panel_d(df):

    print(
        "\n[2/4] Generating Panel D: "
        "Glu vs GABA influence scatter..."
    )

    fig, ax = plt.subplots(
        figsize=(4.4, 3.8)
    )

    stat_lines = []

    # --------------------------------------------------------
    # Cortex and Subcortex
    # --------------------------------------------------------

    for region in REGIONS:

        d = (
            df[
                df["Region_set"] == region
            ]
            .copy()
            .reset_index(drop=True)
        )

        # Keep paired finite observations
        valid = (
            np.isfinite(d["DX_beta_GLU"]) &
            np.isfinite(d["DX_beta_GABA"])
        )

        excluded = int(
            (~valid).sum()
        )

        if excluded > 0:

            print(
                f"WARNING: {excluded} invalid paired "
                f"observations excluded from {region}."
            )

        d = (
            d.loc[valid]
            .reset_index(drop=True)
        )

        n = len(d)

        if n < MINIMUM_ROIS:

            raise ValueError(
                f"{region} contains only {n} valid ROIs. "
                f"At least {MINIMUM_ROIS} are required."
            )

        # Extract data
        x = d[
            "DX_beta_GLU"
        ].to_numpy(dtype=float)

        y = d[
            "DX_beta_GABA"
        ].to_numpy(dtype=float)

        flag = d[
            "Cooks_flag"
        ].to_numpy(dtype=bool)

        # ----------------------------------------------------
        # Pearson correlation
        # ----------------------------------------------------

        if (
            np.std(x) == 0 or
            np.std(y) == 0
        ):

            raise ValueError(
                f"Cannot calculate correlation for {region}: "
                "one variable is constant."
            )

        r = np.corrcoef(
            x,
            y
        )[0, 1]

        if not np.isfinite(r):

            raise ValueError(
                f"Invalid correlation for {region}."
            )

        # ----------------------------------------------------
        # OLS regression and 95% confidence interval
        # ----------------------------------------------------

        regression = calculate_ols_ci(
            x,
            y
        )

        xs = regression["xs"]

        predicted_mean = (
            regression["predicted_mean"]
        )

        CI_lower = (
            regression["CI_lower"]
        )

        CI_upper = (
            regression["CI_upper"]
        )

        color = REGION_COLORS[region]

        # ----------------------------------------------------
        # 95% confidence interval
        # ----------------------------------------------------

        ax.fill_between(
            xs,
            CI_lower,
            CI_upper,
            color=color,
            alpha=0.15,
            linewidth=0,
            zorder=1
        )

        # ----------------------------------------------------
        # Regression line
        # ----------------------------------------------------

        ax.plot(
            xs,
            predicted_mean,
            color=color,
            linewidth=1.4,
            zorder=2
        )

        # ----------------------------------------------------
        # Non-flagged ROIs
        # ----------------------------------------------------

        ax.scatter(
            x[~flag],
            y[~flag],
            s=(
                14 if region == "Cortex"
                else 18
            ),
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3
        )

        # ----------------------------------------------------
        # Cook's-distance flagged ROIs
        # ----------------------------------------------------

        ax.scatter(
            x[flag],
            y[flag],
            s=28,
            color=RED,
            edgecolor=color,
            linewidth=0.9,
            zorder=4
        )

        # ----------------------------------------------------
        # Region-specific statistics
        # ----------------------------------------------------

        n_flagged = int(
            flag.sum()
        )

        stat_lines.append(
            (
                f"{region}: r = {r:.2f}, "
                f"n = {n} ROIs, "
                f"{n_flagged} flagged",
                color
            )
        )

        print(
            f"\n{region} results:"
            f"\n  Pearson r = {r:.4f}"
            f"\n  Number of ROIs = {n}"
            f"\n  Cook's flagged ROIs = {n_flagged}"
            f"\n  OLS slope = {regression['slope']:.6f}"
            f"\n  OLS intercept = {regression['intercept']:.6f}"
            f"\n  R-squared = {regression['R_squared']:.4f}"
        )

    # ========================================================
    # 12. STATISTICS ANNOTATIONS
    # ========================================================

    for k, (txt, color) in enumerate(stat_lines):

        ax.text(
            0.03,
            0.97 - 0.055 * k,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            color=color,
            fontweight="bold"
        )

    # ========================================================
    # 13. AXIS LABELS
    # ========================================================

    ax.set_xlabel(
        "Glutamate diagnosis effect (β)"
    )

    ax.set_ylabel(
        "GABA diagnosis effect (β)"
    )

    # ========================================================
    # 14. LEGEND
    # ========================================================

    handles = [

        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=BLUE,
            markeredgecolor="white",
            label="Cortex ROI"
        ),

        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=ORANGE,
            markeredgecolor="white",
            label="Subcortex ROI"
        ),

        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=RED,
            markeredgecolor=GREY,
            label="Flagged (Cook's D > 4/n)"
        )

    ]

    fig.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.55, 1.0),
        handletextpad=0.2,
        columnspacing=1.0
    )

    # Panel letter
    panel_label(
        fig,
        "d"
    )

    # ========================================================
    # 15. SAVE PDF ONLY
    # ========================================================

    fig.savefig(
        OUTPUT_PDF,
        format="pdf",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nPDF successfully saved:\n{OUTPUT_PDF}"
    )


# ============================================================
# 16. MAIN AUTOMATED PIPELINE
# ============================================================

def main():

    try:

        # Load and validate data
        df = load_data()

        # Generate Panel D
        create_panel_d(df)

        print("\n[3/4] Validating generated PDF...")

        if not os.path.exists(OUTPUT_PDF):

            raise RuntimeError(
                "PDF output was not generated."
            )

        file_size = os.path.getsize(
            OUTPUT_PDF
        )

        if file_size == 0:

            raise RuntimeError(
                "Generated PDF is empty."
            )

        print(
            f"PDF file size: "
            f"{file_size / 1024:.2f} KB"
        )

        print("\n[4/4] Pipeline completed successfully.")

        print("\n" + "=" * 65)

        print(
            "GLU-GABA INFLUENCE ANALYSIS COMPLETED"
        )

        print("=" * 65)

        print("\nGenerated output:")

        print(OUTPUT_PDF)

        print("\nOutput format: PDF only")

        print("\nNo statsmodels dependency required.")

    except Exception as error:

        print("\n" + "=" * 65)

        print("PIPELINE FAILED")

        print("=" * 65)

        print(f"\nError: {error}")

        raise


# ============================================================
# 17. SCRIPT EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
