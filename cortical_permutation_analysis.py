
"""
cortical_permutation_pipeline.py
================================

Automated GLU and GABA cortical network analysis.

Statistical method:
    Freedman-Lane residual permutation test

Reduced model:
    Network ~ Age + Sex + Site + FD

Full model:
    Network ~ Diagnosis + Age + Sex + Site + FD

Diagnosis:
    ASD = 1
    HC  = 0

Outputs:
    figs/GLU/*.pdf
    figs/GABA/*.pdf

    result/GLU/*.csv, *.txt
    result/GABA/*.csv, *.txt

Only PDF figures are saved. No PNG files.

Statsmodels is NOT required.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import os
import re
import traceback
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scipy.stats import t as student_t
from patsy import dmatrix


# ============================================================
# 2. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

FIGS_BASE_DIR = os.path.join(BASE_DIR, "figs")

RESULT_BASE_DIR = os.path.join(BASE_DIR, "result")


INPUT_FILES = {
    "GLU": "glu_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv",
    "GABA": "gaba_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv",
}


# Permutation settings
N_PERM = 2000
SEED = 42

ALPHA = 0.05

# Set this only if automatic FD detection selects the wrong column.
FD_COLUMN_OVERRIDE = None

# Example:
# FD_COLUMN_OVERRIDE = "func_mean_fd"


# ============================================================
# 3. METADATA COLUMN CANDIDATES
# ============================================================

DIAGNOSIS_CANDIDATES = [
    "DX_GROUP",
    "Diagnosis",
    "diagnosis",
]

AGE_CANDIDATES = [
    "AGE_AT_SCAN",
    "AGE",
    "age",
]

SEX_CANDIDATES = [
    "SEX",
    "sex",
    "Gender",
    "gender",
]

SITE_CANDIDATES = [
    "SITE_ID",
    "SITE",
    "site",
    "site_id",
]

FD_CANDIDATES = [
    "func_mean_fd",
    "MeanFD",
    "MEAN_FD",
    "mean_fd",
    "Mean_FD",
    "FD",
    "fd",
    "meanFD",
    "MEANFD",
    "FramewiseDisplacement",
    "MeanFramewiseDisplacement",
    "mean_framewise_displacement",
]


# ============================================================
# 4. NETWORK DEFINITIONS
# ============================================================

NET_ORDER = [
    "NET_Vis",
    "NET_SomMot",
    "NET_DorsAttn",
    "NET_SalVentAttn",
    "NET_Limbic",
    "NET_Cont",
    "NET_Default",
]

NET_SHORT = {
    "NET_Vis": "VN",
    "NET_SomMot": "SMN",
    "NET_DorsAttn": "DAN",
    "NET_SalVentAttn": "VAN",
    "NET_Limbic": "LIM",
    "NET_Cont": "FPN",
    "NET_Default": "DMN",
}

# Original colors preserved
NET_COLORS = {
    "NET_Vis": "#7B1FA2",
    "NET_SomMot": "#5A8FCB",
    "NET_DorsAttn": "#1B7F3A",
    "NET_SalVentAttn": "#C864FA",
    "NET_Limbic": "#D4F5A0",
    "NET_Cont": "#F2A93B",
    "NET_Default": "#D24545",
}

NETWORK_TOKENS = {
    "NET_Vis": {"Vis"},
    "NET_SomMot": {"SomMot"},
    "NET_DorsAttn": {"DorsAttn"},
    "NET_SalVentAttn": {"SalVentAttn"},
    "NET_Limbic": {"Limbic"},
    "NET_Cont": {"Cont"},
    "NET_Default": {"Default"},
}


# ============================================================
# 5. MATPLOTLIB SETTINGS
# ============================================================

# Matplotlib defaults are used on purpose (same as the Jupyter notebook).
# Do NOT set font.family / axes.unicode_minus / pdf.fonttype here,
# otherwise the PDF will not match the notebook figure.


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, description):

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:

        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Could not identify {description} column."
    )


def find_fd_column(df):

    if FD_COLUMN_OVERRIDE is not None:

        if FD_COLUMN_OVERRIDE not in df.columns:
            raise ValueError(
                f"FD column '{FD_COLUMN_OVERRIDE}' "
                "was not found."
            )

        return FD_COLUMN_OVERRIDE

    return find_column(
        df,
        FD_CANDIDATES,
        "FD",
    )


def standardize_diagnosis(series):

    """
    ABIDE:
        DX_GROUP = 1: ASD
        DX_GROUP = 2: HC

    Standardized:
        ASD = 1
        HC = 0
    """

    values = (
        series.astype(str)
        .str.strip()
        .str.upper()
    )

    mapping = {
        "1": 1,
        "2": 0,
        "0": 0,
        "ASD": 1,
        "AUTISM": 1,
        "AUTISM SPECTRUM DISORDER": 1,
        "HC": 0,
        "CONTROL": 0,
        "HEALTHY CONTROL": 0,
        "TYPICAL": 0,
        "TYPICALLY DEVELOPING": 0,
    }

    result = values.map(mapping)

    unknown = values[result.isna()].unique()

    if len(unknown) > 0:
        raise ValueError(
            f"Unrecognized diagnosis values: {unknown.tolist()}"
        )

    return result.astype(int)


def calculate_iqr(values):

    return (
        np.percentile(values, 75)
        -
        np.percentile(values, 25)
    )


def calculate_cohens_d(asd, hc):

    n1 = len(asd)
    n2 = len(hc)

    if n1 < 2 or n2 < 2:
        return np.nan

    pooled_variance = (
        (n1 - 1) * np.var(asd, ddof=1)
        +
        (n2 - 1) * np.var(hc, ddof=1)
    ) / (n1 + n2 - 2)

    if pooled_variance <= 0:
        return np.nan

    pooled_sd = np.sqrt(pooled_variance)

    return (
        np.mean(asd) - np.mean(hc)
    ) / pooled_sd


# ============================================================
# 7. NETWORK FEATURE PREPARATION
# ============================================================

# ---- ROI selection copied from the notebook (cell 0) ----

NB_EXCLUDE_COLS = {
    "subject_x", "subject_y", "SUB_ID", "FILE_ID",
    "Unnamed: 0", "index", "SITE_ID", "SUB_IN_SMP",
    "DX_GROUP", "AGE_AT_SCAN", "SEX", "FIQ", "VIQ", "PIQ",
    "DSM_IV_TR", "HANDEDNESS_SCORES", "HANDEDNESS_CATEGORY",
    "AGE_AT_DIAGNOSIS", "CURRENT_MED_STATUS", "OFF_STIMULANTS_AT_SCAN",
    "ADI_R_SOCIAL_TOTAL_A", "ADI_R_VERBAL_TOTAL_BV",
    "ADI_RRB_TOTAL_C", "ADI_R_ONSET_TOTAL_D", "ADI_R_TOTAL",
    "ADOS_MODULE", "ADOS_TOTAL", "ADOS_COMM", "ADOS_SOCIAL",
    "ADOS_STEREO_BEHAV", "ADOS_RSRCH_RELIABLE",
    "SRS_VERSION", "SRS_RAW_TOTAL", "SRS_AWARENESS",
    "SRS_COGNITION", "SRS_COMMUNICATION", "SRS_MOTIVATION",
    "SRS_MANNERISMS", "SCQ_TOTAL", "AQ_TOTAL",
    "VINELAND_RECEPTIVE_V_SCALED", "VINELAND_EXPRESSIVE_V_SCALED",
    "VINELAND_WRITTEN_V_SCALED", "VINELAND_COMMUNICATION_STANDARD",
    "VINELAND_PERSONAL_V_SCALED", "VINELAND_DOMESTIC_V_SCALED",
    "VINELAND_COMMUNITY_V_SCALED", "VINELAND_DAILYLIVING_STANDARD",
    "VINELAND_INTERPERSONAL_V_SCALED", "VINELAND_PLAY_V_SCALED",
    "VINELAND_COPING_V_SCALED", "VINELAND_SOCIAL_STANDARD",
    "VINELAND_SUM_SCALED", "VINELAND_ABC_STANDARD",
    "WISC_IV_VCI", "WISC_IV_PRI", "WISC_IV_WMI", "WISC_IV_PSI",
    "EYE_STATUS_AT_SCAN", "AGE_AT_MPRAGE", "BMI",
    "func_mean_fd", "func_num_fd", "func_perc_fd",
    "func_gsr", "func_quality", "anat_cnr", "anat_efc",
    "anat_fber", "anat_fwhm", "anat_qi1", "anat_snr",
    "func_dvars", "func_outlier", "func_efc", "func_fber",
    "func_fwhm", "func_snr",
}

NB_EXCLUDE_SUBSTRINGS = [
    "func_", "anat_", "ADOS_", "ADI_R_", "SRS_",
    "VINELAND_", "WISC_", "SCQ_", "AQ_", "HANDEDNESS",
]

NB_TIAN_PREFIXES = (
    "HIP-", "THA-", "PUT-", "CAU-", "NAc-",
    "pGP-", "aGP-", "GP-",
    "lAMY-", "mAMY-", "AMY-",
    "BStem", "VDC", "Brain-Stem",
    "Tian_",
)


def nb_is_excluded(col):
    col = str(col)
    if col in NB_EXCLUDE_COLS:
        return True
    return any(sub in col for sub in NB_EXCLUDE_SUBSTRINGS)


def nb_is_tian_subcortical(col):
    col = str(col)
    if any(col.startswith(p) for p in NB_TIAN_PREFIXES):
        return True
    if re.match(r"^[A-Za-z]{2,6}-(lh|rh|LH|RH)$", col):
        return True
    return False


def nb_get_cortical_network(col):
    """Returns 'Vis', 'SomMot', ... exactly as the notebook does."""
    col = str(col)

    if "7Networks" in col:
        parts = col.split("_")
        try:
            idx = parts.index("7Networks")
            net_idx = idx + 2
            if net_idx < len(parts):
                return parts[net_idx]
        except ValueError:
            pass

    m = re.match(r"^(LH|RH)_([A-Za-z][A-Za-z0-9]+)_\d+$", col)
    if m:
        return m.group(2)

    return None


def prepare_network_features(df, dataset_name, result_dir):

    df = df.copy()

    # Case 1: all seven network columns already exist
    if all(network in df.columns for network in NET_ORDER):

        print(
            f"[{dataset_name}] Using existing NET_* columns."
        )

        for network in NET_ORDER:

            df[network] = pd.to_numeric(
                df[network],
                errors="coerce",
            )

        return df

    # Case 2: partial network columns
    existing = [
        network
        for network in NET_ORDER
        if network in df.columns
    ]

    if existing:

        raise ValueError(
            "Only some NET_* columns are available. "
            "All seven network columns are required."
        )

    # Case 3: aggregate ROI-level Schaefer features
    roi_mapping = {
        network: []
        for network in NET_ORDER
    }

    # Identical ROI selection to the notebook:
    # numeric, not excluded, not Tian subcortical, parsable Schaefer name.
    for column in df.columns:

        if nb_is_excluded(column):
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        if nb_is_tian_subcortical(column):
            continue

        net = nb_get_cortical_network(column)

        if net is None:
            continue

        network = f"NET_{net}"

        if network in roi_mapping:
            roi_mapping[network].append(column)

    missing = [
        network
        for network in NET_ORDER
        if len(roi_mapping[network]) == 0
    ]

    if missing:

        raise ValueError(
            "Unable to identify ROI columns for: "
            f"{missing}. Provide all seven NET_* columns "
            "or ROI-level Schaefer columns with Yeo-7 labels. "
            "Raw ROI-to-ROI edge matrices require a separately "
            "defined edge-to-network aggregation."
        )

    print(
        f"\n[{dataset_name}] Aggregating ROI-level features:"
    )

    mapping_rows = []

    for network in NET_ORDER:

        columns = roi_mapping[network]

        values = df[columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        df[network] = values.mean(
            axis=1,
            skipna=True,
        )

        print(
            f"{network}: {len(columns)} ROI columns"
        )

        for column in columns:

            mapping_rows.append({
                "Network": network,
                "ROI_Column": column,
            })

    mapping_path = os.path.join(
        result_dir,
        "ASD_vs_NT_Network_ROI_Mapping.csv",
    )

    pd.DataFrame(mapping_rows).to_csv(
        mapping_path,
        index=False,
    )

    print(
        f"ROI mapping saved: {mapping_path}"
    )

    return df


# ============================================================
# 8. BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    q_values = np.full(
        len(p_values),
        np.nan,
    )

    valid = np.isfinite(p_values)

    p = p_values[valid]

    m = len(p)

    if m == 0:
        return q_values

    order = np.argsort(p)

    ranked_p = p[order]

    ranked_q = (
        ranked_p * m
        /
        np.arange(1, m + 1)
    )

    ranked_q = np.minimum.accumulate(
        ranked_q[::-1]
    )[::-1]

    ranked_q = np.clip(
        ranked_q,
        0,
        1,
    )

    restored = np.empty(m)

    restored[order] = ranked_q

    q_values[valid] = restored

    return q_values


# ============================================================
# 9. FREEDMAN-LANE PERMUTATION ANALYSIS
# ============================================================

def run_freedman_lane(
    df,
    outcome,
    network_index,
):

    required = [
        outcome,
        "Diagnosis",
        "AGE",
        "SEX",
        "SITE",
        "FD",
    ]

    sub = df[required].copy()

    sub = sub.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    sub[outcome] = pd.to_numeric(
        sub[outcome],
        errors="coerce",
    )

    sub["AGE"] = pd.to_numeric(
        sub["AGE"],
        errors="coerce",
    )

    sub["FD"] = pd.to_numeric(
        sub["FD"],
        errors="coerce",
    )

    sub["Diagnosis"] = pd.to_numeric(
        sub["Diagnosis"],
        errors="coerce",
    )

    sub = sub.dropna().copy()

    sub["Diagnosis"] = sub["Diagnosis"].astype(int)

    n_asd = int(
        (sub["Diagnosis"] == 1).sum()
    )

    n_hc = int(
        (sub["Diagnosis"] == 0).sum()
    )

    if n_asd < 2 or n_hc < 2:
        raise ValueError(
            f"{outcome}: insufficient ASD or HC subjects."
        )

    if len(sub) < 20:
        raise ValueError(
            f"{outcome}: fewer than 20 complete observations."
        )

    # Reduced and full design matrices
    reduced_formula = (
        "1 + AGE + C(SEX) + C(SITE) + FD"
    )

    full_formula = (
        "1 + Diagnosis + AGE + C(SEX) + C(SITE) + FD"
    )

    Xr = dmatrix(
        reduced_formula,
        data=sub,
        return_type="dataframe",
    )

    Xf = dmatrix(
        full_formula,
        data=sub,
        return_type="dataframe",
    )

    Xr_matrix = np.asarray(Xr, dtype=float)
    Xf_matrix = np.asarray(Xf, dtype=float)

    y = sub[outcome].to_numpy(dtype=float)

    n = len(y)

    rank_r = np.linalg.matrix_rank(Xr_matrix)
    rank_f = np.linalg.matrix_rank(Xf_matrix)

    if rank_r < Xr_matrix.shape[1]:
        raise ValueError(
            f"{outcome}: reduced model is rank deficient."
        )

    if rank_f < Xf_matrix.shape[1]:
        raise ValueError(
            f"{outcome}: full model is rank deficient."
        )

    df_resid = n - rank_f

    if df_resid <= 0:
        raise ValueError(
            f"{outcome}: insufficient residual degrees of freedom."
        )

    diagnosis_index = Xf.columns.get_loc("Diagnosis")

    # --------------------------------------------------------
    # Reduced model
    # --------------------------------------------------------

    reduced_coef = np.linalg.lstsq(
        Xr_matrix,
        y,
        rcond=None,
    )[0]

    fitted_reduced = Xr_matrix @ reduced_coef

    residuals_reduced = y - fitted_reduced

    # --------------------------------------------------------
    # Full model
    # --------------------------------------------------------

    XtX_inverse = np.linalg.pinv(
        Xf_matrix.T @ Xf_matrix
    )

    full_coef = (
        XtX_inverse
        @ Xf_matrix.T
        @ y
    )

    full_residuals = (
        y - Xf_matrix @ full_coef
    )

    sigma_squared = (
        np.sum(full_residuals ** 2)
        /
        df_resid
    )

    covariance_beta = (
        sigma_squared * XtX_inverse
    )

    standard_errors = np.sqrt(
        np.maximum(
            np.diag(covariance_beta),
            0,
        )
    )

    real_beta = full_coef[diagnosis_index]

    se_beta = standard_errors[diagnosis_index]

    if not np.isfinite(se_beta) or se_beta <= 0:
        raise ValueError(
            f"{outcome}: invalid diagnosis standard error."
        )

    # --------------------------------------------------------
    # Parametric inference
    # --------------------------------------------------------

    t_statistic = real_beta / se_beta

    parametric_p = (
        2
        *
        student_t.sf(
            abs(t_statistic),
            df=df_resid,
        )
    )

    t_critical = student_t.ppf(
        0.975,
        df=df_resid,
    )

    ci_lower = (
        real_beta - t_critical * se_beta
    )

    ci_upper = (
        real_beta + t_critical * se_beta
    )

    # --------------------------------------------------------
    # Freedman-Lane permutation
    # --------------------------------------------------------

    full_pseudoinverse = np.linalg.pinv(
        Xf_matrix
    )

    diagnosis_weights = (
        full_pseudoinverse[diagnosis_index, :]
    )

    # Verify coefficient calculation
    beta_check = diagnosis_weights @ y

    if not np.isclose(
        beta_check,
        real_beta,
        rtol=1e-7,
        atol=1e-9,
    ):
        raise RuntimeError(
            f"{outcome}: OLS coefficient verification failed."
        )

    null_betas = np.empty(
        N_PERM,
        dtype=float,
    )

    # Same as the notebook: a fresh generator with the SAME seed for
    # every network (the notebook calls default_rng(SEED) inside the
    # function for each network). Using SEED + network_index gives
    # different null distributions and therefore a different plot.
    rng = np.random.default_rng(
        SEED
    )

    for permutation in range(N_PERM):

        permuted_residuals = rng.permutation(
            residuals_reduced
        )

        y_permuted = (
            fitted_reduced
            +
            permuted_residuals
        )

        null_betas[permutation] = (
            diagnosis_weights @ y_permuted
        )

    valid_null = null_betas[
        np.isfinite(null_betas)
    ]

    permutation_p = (
        np.sum(
            np.abs(valid_null) >= abs(real_beta)
        ) + 1
    ) / (
        len(valid_null) + 1
    )

    # --------------------------------------------------------
    # Descriptive statistics
    # --------------------------------------------------------

    asd = sub.loc[
        sub["Diagnosis"] == 1,
        outcome,
    ].to_numpy(dtype=float)

    hc = sub.loc[
        sub["Diagnosis"] == 0,
        outcome,
    ].to_numpy(dtype=float)

    result = {

        "Outcome": outcome,

        "N_total": n,
        "N_ASD": n_asd,
        "N_NT": n_hc,

        "ASD_Mean": np.mean(asd),
        "ASD_SD": np.std(asd, ddof=1),
        "ASD_Median": np.median(asd),
        "ASD_IQR": calculate_iqr(asd),

        "NT_Mean": np.mean(hc),
        "NT_SD": np.std(hc, ddof=1),
        "NT_Median": np.median(hc),
        "NT_IQR": calculate_iqr(hc),

        "Mean_Difference_ASD_minus_NT": (
            np.mean(asd) - np.mean(hc)
        ),

        "Cohens_d": calculate_cohens_d(
            asd,
            hc,
        ),

        "Adjusted_Beta_Diagnosis": real_beta,
        "Adjusted_SE": se_beta,

        "CI95_Lower": ci_lower,
        "CI95_Upper": ci_upper,

        "Parametric_p": parametric_p,
        "Permutation_p": permutation_p,

        "N_Permutations": len(valid_null),
    }

    null_df = pd.DataFrame({

        "Outcome": outcome,

        "Permutation": np.arange(
            1,
            len(valid_null) + 1,
        ),

        "Null_Beta": valid_null,

    })

    return result, null_df, valid_null


# ============================================================
# 10. ORIGINAL VIOLIN PLOT
#     IDENTICAL TO NOTEBOOK (PDF ONLY)
# ============================================================

def create_violin_plot(
    results_df,
    null_distributions,
    output_dir,
    dataset_name,
):
    """
    Line-for-line port of plot_permutation_violin() from the notebook.
    Only difference: saves PDF only (no PNG) and no plt.show().
    """

    networks = [
        n for n in NET_ORDER
        if n in null_distributions
    ]

    if not networks:
        raise ValueError(
            "No valid null distributions available for plotting."
        )

    positions = np.arange(
        1,
        len(networks) + 1
    )

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    violin_data = [
        null_distributions[n]
        for n in networks
    ]

    parts = ax.violinplot(
        violin_data,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False
    )

    # Violin appearance
    for i, body in enumerate(parts["bodies"]):

        net = networks[i]

        body.set_facecolor(NET_COLORS.get(net, "#888888"))
        body.set_edgecolor("black")
        body.set_alpha(0.80)
        body.set_linewidth(1.0)

    # Real beta + null interval
    for i, net in enumerate(networks):

        x = positions[i]

        null_vals = np.asarray(null_distributions[net])
        null_vals = null_vals[np.isfinite(null_vals)]

        row = results_df[results_df["Outcome"] == net]

        if len(row) == 0:
            continue

        row = row.iloc[0]

        real_beta = row["Adjusted_Beta_Diagnosis"]
        q_value = row["FDR_q"]

        lower = np.percentile(null_vals, 2.5)
        upper = np.percentile(null_vals, 97.5)

        # Null 95% band
        ax.hlines(lower, x - 0.28, x + 0.28,
                  color="gray", linewidth=3, zorder=4)

        ax.hlines(upper, x - 0.28, x + 0.28,
                  color="gray", linewidth=3, zorder=4)

        # Observed beta
        ax.hlines(real_beta, x - 0.28, x + 0.28,
                  color="black", linewidth=3.5, zorder=5)

        # FDR significance star
        if pd.notna(q_value) and q_value < ALPHA:

            y_range = max(
                np.max(np.abs(null_vals)),
                abs(real_beta),
                1e-10
            )

            y_star = max(upper, real_beta) + 0.08 * y_range

            ax.text(
                x,
                y_star,
                "*",
                ha="center",
                va="bottom",
                fontsize=24,
                fontweight="bold",
                color="black"
            )

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.05 * abs(ymin), ymax + 0.15 * abs(ymax))

    # Zero line
    ax.axhline(
        0,
        color="black",
        linewidth=1,
        linestyle="--",
        alpha=0.5,
        zorder=1
    )

    # Axes
    ax.set_xticks(positions)

    ax.set_xticklabels(
        [NET_SHORT.get(n, n) for n in networks],
        fontsize=16
    )

    ax.set_ylabel("Adjusted ASD vs NT β", fontsize=17)
    ax.set_xlabel("Cortical network", fontsize=17)

    ax.set_title(
        "ASD vs NT — Freedman–Lane Permutation Test",
        fontsize=19,
        pad=15
    )

    ax.tick_params(axis="y", labelsize=14)

    # Legend
    legend_elements = [
        Line2D([0], [0], color="gray", lw=3,
               label="95% permutation null interval"),
        Line2D([0], [0], color="black", lw=3.5,
               label="Observed adjusted β"),
        Line2D([0], [0], marker="*", color="black",
               linestyle="None", markersize=13,
               label="FDR q < 0.05"),
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper right",
        frameon=False,
        fontsize=12
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    # SAVE PDF ONLY
    pdf_path = os.path.join(
        output_dir,
        "ASD_vs_NT_Permutation_Violin_FreedmanLane.pdf",
    )

    fig.savefig(
        pdf_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[{dataset_name}] PDF figure saved: {pdf_path}")


# ============================================================
# 11. SAVE ANALYSIS SUMMARY
# ============================================================

def save_analysis_summary(
    results_df,
    dataset_name,
    output_path,
):

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "FREEDMAN-LANE CORTICAL NETWORK ANALYSIS\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(f"Dataset: {dataset_name}\n")

        f.write(f"Permutations: {N_PERM}\n")

        f.write(f"Random seed: {SEED}\n")

        f.write(f"Significance threshold: {ALPHA}\n\n")

        f.write(
            "Diagnosis coding:\n"
            "ASD = 1\n"
            "HC = 0\n\n"
        )

        f.write(
            "Reduced model:\n"
            "Network ~ Age + Sex + Site + FD\n\n"
        )

        f.write(
            "Full model:\n"
            "Network ~ Diagnosis + Age + Sex + Site + FD\n\n"
        )

        f.write(
            "Permutation method:\n"
            "Freedman-Lane residual permutation\n\n"
        )

        f.write(
            "FDR correction:\n"
            "Benjamini-Hochberg across successfully analyzed networks\n\n"
        )

        f.write(
            "OLS inference calculated using NumPy and SciPy.\n"
            "Statsmodels is not required.\n\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(
            results_df.to_string(index=False)
        )

        significant = results_df[
            results_df["Significant_FDR"]
        ]

        f.write(
            f"\n\nFDR-significant networks: {len(significant)}\n"
        )

        if len(significant) > 0:

            f.write(
                significant[
                    [
                        "Outcome",
                        "Adjusted_Beta_Diagnosis",
                        "Permutation_p",
                        "FDR_q",
                    ]
                ].to_string(index=False)
            )

        else:

            f.write(
                "\nNo networks reached FDR significance.\n"
            )


# ============================================================
# 12. RUN ONE DATASET
# ============================================================

def run_pipeline(dataset_name, filename):

    print("\n" + "=" * 75)

    print(
        f"STARTING {dataset_name} ANALYSIS"
    )

    print("=" * 75)

    input_path = os.path.join(
        DATA_DIR,
        filename,
    )

    figs_dir = os.path.join(
        FIGS_BASE_DIR,
        dataset_name,
    )

    result_dir = os.path.join(
        RESULT_BASE_DIR,
        dataset_name,
    )

    os.makedirs(figs_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # Load data
    print(f"\nReading: {input_path}")

    df = pd.read_csv(input_path)

    print(
        f"Original data shape: {df.shape}"
    )

    # Identify metadata columns
    diagnosis_col = find_column(
        df,
        DIAGNOSIS_CANDIDATES,
        "diagnosis",
    )

    age_col = find_column(
        df,
        AGE_CANDIDATES,
        "age",
    )

    sex_col = find_column(
        df,
        SEX_CANDIDATES,
        "sex",
    )

    site_col = find_column(
        df,
        SITE_CANDIDATES,
        "site",
    )

    fd_col = find_fd_column(df)

    print("\nIdentified columns:")

    print("Diagnosis:", diagnosis_col)
    print("Age:", age_col)
    print("Sex:", sex_col)
    print("Site:", site_col)
    print("FD:", fd_col)

    # Standardize metadata
    df["Diagnosis"] = standardize_diagnosis(
        df[diagnosis_col]
    )

    df["AGE"] = pd.to_numeric(
        df[age_col],
        errors="coerce",
    )

    df["SEX"] = (
        df[sex_col].astype(str).str.strip()
    )

    df["SITE"] = (
        df[site_col].astype(str).str.strip()
    )

    df["FD"] = pd.to_numeric(
        df[fd_col],
        errors="coerce",
    )

    print("\nDiagnosis counts:")

    print(
        df["Diagnosis"].value_counts().sort_index()
    )

    # Prepare network features
    df = prepare_network_features(
        df,
        dataset_name,
        result_dir,
    )

    # Run seven networks
    all_results = []

    all_null_distributions = {}

    failed_networks = []

    for network_index, network in enumerate(NET_ORDER):

        print("\n" + "-" * 65)

        print(
            f"[{dataset_name}] Processing {network}"
        )

        try:

            result, null_df, null_values = run_freedman_lane(
                df=df,
                outcome=network,
                network_index=network_index,
            )

            all_results.append(result)

            all_null_distributions[network] = (
                null_values
            )

            print(
                f"Adjusted beta: "
                f"{result['Adjusted_Beta_Diagnosis']:.6f}"
            )

            print(
                f"Permutation p: "
                f"{result['Permutation_p']:.6f}"
            )

        except Exception as error:

            print(
                f"[WARNING] {network} failed: {error}"
            )

            failed_networks.append({
                "Network": network,
                "Error": str(error),
            })

            traceback.print_exc()

    if len(all_results) == 0:

        raise RuntimeError(
            f"{dataset_name}: no networks were successfully analyzed."
        )

    # Results DataFrame
    results_df = pd.DataFrame(
        all_results
    )

    # BH-FDR
    results_df["FDR_q"] = benjamini_hochberg(
        results_df["Permutation_p"].values
    )

    results_df["Significant_FDR"] = (
        results_df["FDR_q"] < ALPHA
    )

    results_df = results_df.sort_values(
        "FDR_q",
        ascending=True,
    ).reset_index(drop=True)

    # Save main results
    results_path = os.path.join(
        result_dir,
        "ASD_vs_NT_FreedmanLane_Results.csv",
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    print(
        f"\nResults CSV saved: {results_path}"
    )

    # Save significant networks
    significant_df = results_df[
        results_df["Significant_FDR"]
    ].copy()

    significant_path = os.path.join(
        result_dir,
        "ASD_vs_NT_FDR_Significant_Networks.csv",
    )

    significant_df.to_csv(
        significant_path,
        index=False,
    )

    print(
        f"Significant results saved: {significant_path}"
    )

    # Save null distributions
    null_frames = []

    for network, values in all_null_distributions.items():

        null_frames.append(
            pd.DataFrame({

                "Outcome": network,

                "Permutation": np.arange(
                    1,
                    len(values) + 1,
                ),

                "Null_Beta": values,

            })
        )

    null_df = pd.concat(
        null_frames,
        ignore_index=True,
    )

    null_path = os.path.join(
        result_dir,
        "ASD_vs_NT_Permutation_Null_Distributions.csv",
    )

    null_df.to_csv(
        null_path,
        index=False,
    )

    print(
        f"Null distributions saved: {null_path}"
    )

    # Save summary
    summary_path = os.path.join(
        result_dir,
        "ASD_vs_NT_Permutation_Analysis_Summary.txt",
    )

    save_analysis_summary(
        results_df,
        dataset_name,
        summary_path,
    )

    print(
        f"Summary saved: {summary_path}"
    )

    # Save PDF only
    create_violin_plot(
        results_df=results_df,
        null_distributions=all_null_distributions,
        output_dir=figs_dir,
        dataset_name=dataset_name,
    )

    # Failed networks report
    if failed_networks:

        failed_path = os.path.join(
            result_dir,
            "Failed_Networks.csv",
        )

        pd.DataFrame(failed_networks).to_csv(
            failed_path,
            index=False,
        )

        print(
            f"Failed networks report: {failed_path}"
        )

    # Print final results
    print("\n" + "=" * 75)

    print(
        f"{dataset_name} FINAL RESULTS"
    )

    print("=" * 75)

    display_columns = [
        "Outcome",
        "N_total",
        "N_ASD",
        "N_NT",
        "Adjusted_Beta_Diagnosis",
        "CI95_Lower",
        "CI95_Upper",
        "Parametric_p",
        "Permutation_p",
        "FDR_q",
        "Significant_FDR",
    ]

    print(
        results_df[display_columns].to_string(
            index=False
        )
    )

    print(
        f"\nFDR-significant networks: "
        f"{len(significant_df)}"
    )

    print(
        f"{dataset_name} analysis completed."
    )

    return results_df


# ============================================================
# 13. MAIN AUTOMATED PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 75)

    print(
        "AUTOMATED GLU / GABA CORTICAL PERMUTATION PIPELINE"
    )

    print("=" * 75)

    print(
        f"Project directory: {BASE_DIR}"
    )

    print(
        f"Data directory: {DATA_DIR}"
    )

    os.makedirs(
        FIGS_BASE_DIR,
        exist_ok=True,
    )

    os.makedirs(
        RESULT_BASE_DIR,
        exist_ok=True,
    )

    if not os.path.isdir(DATA_DIR):

        raise FileNotFoundError(
            f"Data folder not found: {DATA_DIR}"
        )

    # Identify available datasets
    available_datasets = {}

    for dataset_name, filename in INPUT_FILES.items():

        input_path = os.path.join(
            DATA_DIR,
            filename,
        )

        if os.path.isfile(input_path):

            available_datasets[dataset_name] = filename

        else:

            print(
                f"\n[WARNING] {dataset_name} input not found:"
            )

            print(input_path)

    if not available_datasets:

        raise FileNotFoundError(
            "Neither GLU nor GABA input file was found. "
            "Check filenames and the data folder."
        )

    successful = []
    failed = []

    # Process GLU and GABA independently
    for dataset_name, filename in available_datasets.items():

        try:

            run_pipeline(
                dataset_name,
                filename,
            )

            successful.append(dataset_name)

        except Exception as error:

            print("\n" + "=" * 75)

            print(
                f"[ERROR] {dataset_name} analysis failed."
            )

            print(str(error))

            traceback.print_exc()

            failed.append(dataset_name)

    # Final report
    print("\n" + "=" * 75)

    print(
        "AUTOMATED PIPELINE FINISHED"
    )

    print("=" * 75)

    print(
        "Successful datasets:",
        successful,
    )

    print(
        "Failed datasets:",
        failed,
    )

    print(
        f"\nPDF figures: {FIGS_BASE_DIR}"
    )

    print(
        f"CSV and summary results: {RESULT_BASE_DIR}"
    )

    if not successful:

        raise RuntimeError(
            "Both GLU and GABA analyses failed. "
            "Check the error messages above."
        )

    print(
        "\nPipeline execution completed successfully."
    )


# ============================================================
# 14. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
