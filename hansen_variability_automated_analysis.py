
"""
hansen_variability_automated_pipeline.py
=========================================

Automated Hansen-style variability analysis for GLU and GABA.

CORTEX:
    Schaefer-400 parcels -> 7 Yeo networks

SUBCORTEX:
    Tian-S4 parcels -> 7 bilateral subcortical regions

ANALYSIS:
    1. Covariate adjustment: Age + Sex + Site + FD
    2. Inter-individual coefficient of variation
    3. Inter-regional coefficient of variation
    4. Regional-to-population CV ratio
    5. Bootstrap test (10,000 resamples)
    6. ASD vs HC paired Wilcoxon comparison
    7. Original Hansen-style 3x2 figure

OUTPUT:
    PDF figures only (no PNG).

DEPENDENCIES:
    numpy, pandas, matplotlib, seaborn, scipy, patsy

Statsmodels is NOT required.
"""

# ==========================================================
# 0. IMPORTS
# ==========================================================

import os
import sys
import traceback
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

from scipy.stats import wilcoxon, mannwhitneyu
from patsy import dmatrix


# ==========================================================
# 1. AUTOMATED PATHS
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

FIGS_BASE_DIR = os.path.join(
    BASE_DIR,
    "figs"
)

RESULT_BASE_DIR = os.path.join(
    BASE_DIR,
    "result"
)


# Input filenames
INPUT_FILES = {
    "GLU": "glu_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv",
    "GABA": "gaba_cpac_schaefer400_tianS4_balanced_AGE_SEX_FD_matched.csv",
}


# ==========================================================
# 2. ANALYSIS SETTINGS
# ==========================================================

N_BOOT = 10000

SEED = 42

MEAN_FLOOR = 0.1

PCTL = 5

GROUP_TEST = "wilcoxon"

ALPHA = 0.05

# Set manually if required.
# Example: FD_COLUMN_OVERRIDE = "func_mean_fd"

FD_COLUMN_OVERRIDE = None


TRACER_LABEL = {
    "GLU": "mGluR5-FC",
    "GABA": "GABA-FC",
}


# ==========================================================
# 3. PLOT SETTINGS
# ==========================================================

mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.unicode_minus"] = False

sns.set_style("white")


# ==========================================================
# 4. METADATA COLUMN CANDIDATES
# ==========================================================

DIAGNOSIS_CANDIDATES = [
    "DX_GROUP",
    "Diagnosis",
]

AGE_CANDIDATES = [
    "AGE_AT_SCAN",
    "AGE",
]

SEX_CANDIDATES = [
    "SEX",
    "sex",
]

SITE_CANDIDATES = [
    "SITE_ID",
    "SITE",
]

FD_CANDIDATES = [
    "func_mean_fd",
    "MeanFD",
    "MEAN_FD",
    "mean_fd",
    "Mean_FD",
    "meanFD",
    "MEANFD",
    "FD",
    "fd",
    "FramewiseDisplacement",
    "MeanFramewiseDisplacement",
    "mean_framewise_displacement",
]


# ==========================================================
# 5. HELPER FUNCTIONS
# ==========================================================

def find_column(df, candidates, description):

    lookup = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:

        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Cannot identify {description} column. "
        f"Available columns: {list(df.columns[:30])}"
    )


def find_fd_column(df):

    if FD_COLUMN_OVERRIDE is not None:

        if FD_COLUMN_OVERRIDE not in df.columns:
            raise ValueError(
                f"FD column not found: {FD_COLUMN_OVERRIDE}"
            )

        return FD_COLUMN_OVERRIDE

    lookup = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in FD_CANDIDATES:

        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    fd_like = [
        c for c in df.columns
        if any(
            term in str(c).lower()
            for term in (
                "fd",
                "framewise",
                "displacement",
            )
        )
    ]

    mean_fd = [
        c for c in fd_like
        if "mean" in str(c).lower()
    ]

    if mean_fd:
        return mean_fd[0]

    if fd_like:
        return fd_like[0]

    raise ValueError(
        "No FD column could be identified."
    )


def standardize_diagnosis(series):

    """
    ABIDE:
        DX_GROUP = 1 -> ASD
        DX_GROUP = 2 -> HC

    Standardized:
        Diagnosis = 1 -> ASD
        Diagnosis = 0 -> HC
    """

    values = (
        series.astype(str)
        .str.strip()
        .str.upper()
    )

    mapping = {
        "1": 1,
        "2": 0,
        "ASD": 1,
        "AUTISM": 1,
        "HC": 0,
        "CONTROL": 0,
    }

    diagnosis = values.map(mapping)

    unknown = values[diagnosis.isna()].unique()

    if len(unknown) > 0:
        raise ValueError(
            f"Unknown diagnosis values: {unknown.tolist()}"
        )

    return diagnosis.astype(int)


def create_age_stage(age):

    if pd.isna(age):
        return np.nan

    if age < 12:
        return "Childhood"

    if age < 18:
        return "Adolescence"

    return "Adulthood"


def safe_region_filename(region):

    return (
        str(region)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("(", "")
        .replace(")", "")
    )


# ==========================================================
# 6. LOAD AND PREPARE DATA
# ==========================================================

def load_and_prepare_data(
    data_path,
    tracer_name,
):

    print("\nLoading input data:")
    print(data_path)

    df = pd.read_csv(data_path).copy()

    print(
        f"[{tracer_name}] Original data shape: {df.shape}"
    )

    # ------------------------------------------------------
    # Identify metadata
    # ------------------------------------------------------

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

    print("\nIdentified metadata columns:")

    print("Diagnosis:", diagnosis_col)
    print("Age:", age_col)
    print("Sex:", sex_col)
    print("Site:", site_col)
    print("FD:", fd_col)

    # ------------------------------------------------------
    # Standardize diagnosis
    # ------------------------------------------------------

    df["Diagnosis"] = standardize_diagnosis(
        df[diagnosis_col]
    )

    df["AGE_AT_SCAN"] = pd.to_numeric(
        df[age_col],
        errors="coerce",
    )

    df["SEX"] = (
        df[sex_col]
        .astype("category")
    )

    df["SITE_ID"] = (
        df[site_col]
        .astype("category")
    )

    df["func_mean_fd"] = pd.to_numeric(
        df[fd_col],
        errors="coerce",
    )

    # ------------------------------------------------------
    # Age stage
    # ------------------------------------------------------

    df["Age_Stage"] = (
        df["AGE_AT_SCAN"]
        .apply(create_age_stage)
    )

    print("\nDiagnosis counts:")

    print(
        df["Diagnosis"]
        .value_counts()
        .sort_index()
    )

    # ======================================================
    # CORTEX: SCHAEFER-400 YEO NETWORKS
    # ======================================================

    print("\nPreparing cortical Yeo networks...")

    schaefer_cols = [
        c for c in df.columns
        if str(c).startswith("7Networks_")
    ]

    if len(schaefer_cols) == 0:

        raise ValueError(
            "No Schaefer ROI columns starting with "
            "'7Networks_' were found."
        )

    net_names = sorted({
        c.split("_")[2]
        for c in schaefer_cols
        if len(c.split("_")) >= 4
    })

    network_cols = []

    network_mapping_rows = []

    for net in net_names:

        roi_list = [
            c for c in schaefer_cols
            if (
                len(c.split("_")) >= 4
                and c.split("_")[2] == net
            )
        ]

        col = f"YEO_{net}"

        numeric_values = df[roi_list].apply(
            pd.to_numeric,
            errors="coerce",
        )

        df[col] = numeric_values.mean(
            axis=1,
            skipna=True,
        )

        network_cols.append(col)

        print(
            f"   {col:<18s} <- {len(roi_list)} Schaefer parcels"
        )

        for roi in roi_list:

            network_mapping_rows.append({
                "Region_Type": "Cortex",
                "Network": col,
                "ROI_Column": roi,
            })

    print(
        "Schaefer parcels:",
        len(schaefer_cols),
        "| Cortical networks:",
        len(network_cols),
    )

    if len(network_cols) != 7:

        warnings.warn(
            f"Expected 7 Yeo networks, found {len(network_cols)}."
        )

    # ======================================================
    # SUBCORTEX: TIAN S4
    # ======================================================

    print("\nPreparing Tian-S4 subcortical regions...")

    tian_groups = {

        "Hippocampus": ("HIP",),

        "Amygdala": ("lAMY", "mAMY"),

        "Thalamus": ("THA",),

        "Putamen": ("PUT",),

        "Caudate": ("CAU",),

        "Accumbens": ("NAc",),

        "Pallidum": ("pGP", "aGP"),

    }

    tian_cols = [
        c for c in df.columns
        if (
            str(c).endswith(("-rh", "-lh"))
            and not str(c).startswith("7Networks_")
        )
    ]

    subcortical_regions = []

    for region, prefixes in tian_groups.items():

        rois = [
            c for c in tian_cols
            if str(c).startswith(prefixes)
        ]

        if rois:

            numeric_values = df[rois].apply(
                pd.to_numeric,
                errors="coerce",
            )

            df[region] = numeric_values.mean(
                axis=1,
                skipna=True,
            )

            subcortical_regions.append(region)

            print(
                f"   {region:<12s} <- {len(rois)} Tian parcels"
            )

            for roi in rois:

                network_mapping_rows.append({
                    "Region_Type": "Subcortex",
                    "Network": region,
                    "ROI_Column": roi,
                })

        else:

            warnings.warn(
                f"No Tian-S4 parcels found for {region}."
            )

    print(
        "Tian parcels identified:",
        len(tian_cols),
    )

    print(
        "Subcortical regions:",
        subcortical_regions,
    )

    print(
        "Total regions:",
        len(network_cols) + len(subcortical_regions),
    )

    if len(network_cols) == 0 or len(subcortical_regions) == 0:

        raise ValueError(
            "Cortical or subcortical region preparation failed."
        )

    return (
        df,
        network_cols,
        subcortical_regions,
        network_mapping_rows,
    )


# ==========================================================
# 7. YEO NETWORK DISPLAY LABELS
# ==========================================================

YEO_NUM_TO_LABEL = {
    "1": "VIS",
    "2": "SMN",
    "3": "DAN",
    "4": "VAN",
    "5": "LIM",
    "6": "FPN",
    "7": "DMN",
}

YEO_FULL_NAME = {

    "VIS": "Visual",

    "SMN": "Somatomotor",

    "DAN": "Dorsal Attention",

    "VAN": "Ventral Attention (Salience)",

    "LIM": "Limbic",

    "FPN": "Frontoparietal",

    "DMN": "Default Mode",

}


def yeo_label(net):

    t = str(net).strip()

    low = t.lower()

    if t.endswith(".0"):
        t = t[:-2]

    if t in YEO_NUM_TO_LABEL:
        return YEO_NUM_TO_LABEL[t]

    rules = [

        (("vis",), "VIS"),

        (("som", "smn", "motor"), "SMN"),

        (("dors", "dan"), "DAN"),

        (("sal", "vent", "van"), "VAN"),

        (("limbic", "lim"), "LIM"),

        (("cont", "front", "fpn"), "FPN"),

        (("default", "dmn"), "DMN"),

    ]

    for keys, label in rules:

        if any(k in low for k in keys):
            return label

    return t


def create_region_labels(network_cols):

    labels = {}

    for column in network_cols:

        network_name = column.replace(
            "YEO_",
            "",
            1,
        )

        labels[column] = yeo_label(
            network_name
        )

    return labels


# ==========================================================
# 8. COVARIATE ADJUSTMENT
# ==========================================================

def adjust_for_covariates(
    df,
    network_cols,
    subcortical_regions,
    use_fd=True,
):

    """
    Region ~ Age + Sex + Site + FD

    Diagnosis is NOT regressed out.

    Adjusted value:
        residual + original region mean
    """

    regions = (
        network_cols
        +
        subcortical_regions
    )

    required = [
        "Diagnosis",
        "AGE_AT_SCAN",
        "SEX",
        "SITE_ID",
    ]

    if use_fd:
        required.append("func_mean_fd")

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required covariates: {missing}"
        )

    adf = df[
        required + regions
    ].copy()

    adf["AGE_AT_SCAN"] = pd.to_numeric(
        adf["AGE_AT_SCAN"],
        errors="coerce",
    )

    if use_fd:

        adf["func_mean_fd"] = pd.to_numeric(
            adf["func_mean_fd"],
            errors="coerce",
        )

    for region in regions:

        adf[region] = pd.to_numeric(
            adf[region],
            errors="coerce",
        )

    adf = adf.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Complete cases for metadata
    adf = adf.dropna(
        subset=required
    ).copy()

    adf["SEX"] = adf["SEX"].astype("category")

    adf["SITE_ID"] = adf["SITE_ID"].astype("category")

    print(
        f"\nComplete metadata cases: {len(adf)}"
    )

    print(
        f"HC={(adf.Diagnosis == 0).sum()} | "
        f"ASD={(adf.Diagnosis == 1).sum()}"
    )

    terms = (
        "AGE_AT_SCAN + C(SEX) + C(SITE_ID)"
    )

    if use_fd:
        terms += " + func_mean_fd"

    print(
        "\nCovariate adjustment model:"
    )

    print(
        f"Region ~ {terms}"
    )

    rows = []

    # ------------------------------------------------------
    # Adjust each region independently
    # ------------------------------------------------------

    for region in regions:

        columns = [
            region,
            "AGE_AT_SCAN",
            "SEX",
            "SITE_ID",
        ]

        if use_fd:
            columns.append("func_mean_fd")

        md = adf[columns].dropna().copy()

        if len(md) < 20:

            print(
                f"Skipping {region}: only {len(md)} observations"
            )

            continue

        # Design matrix
        X = dmatrix(
            terms,
            data=md,
            return_type="dataframe",
        )

        X_matrix = np.asarray(
            X,
            dtype=float,
        )

        y = md[region].to_numpy(
            dtype=float
        )

        # OLS using NumPy
        coefficients = np.linalg.lstsq(
            X_matrix,
            y,
            rcond=None,
        )[0]

        predicted = X_matrix @ coefficients

        residuals = y - predicted

        # R-squared
        ss_res = np.sum(
            residuals ** 2
        )

        ss_total = np.sum(
            (y - y.mean()) ** 2
        )

        r_squared = (
            1 - ss_res / ss_total
            if ss_total > 0
            else np.nan
        )

        # Preserve original calculation:
        # Adjusted = residual + original region mean
        adf.loc[
            md.index,
            f"{region}_AdjustedPredicted",
        ] = predicted

        adf.loc[
            md.index,
            f"{region}_AdjustedResidual",
        ] = residuals

        adf.loc[
            md.index,
            f"{region}_Adjusted",
        ] = (
            residuals + md[region].mean()
        )

        rows.append([

            region,

            len(md),

            r_squared,

            np.std(
                residuals,
                ddof=1,
            ),

        ])

        print(
            f"{region:<25s} "
            f"N={len(md):4d} "
            f"R2={r_squared:.4f} "
            f"ResSD={np.std(residuals, ddof=1):.6f}"
        )

    summ = pd.DataFrame(
        rows,
        columns=[
            "Region",
            "N",
            "R_squared",
            "Adjusted_Residual_SD",
        ],
    )

    if summ.empty:

        raise RuntimeError(
            "No regions were successfully covariate-adjusted."
        )

    hc = adf[
        adf["Diagnosis"] == 0
    ].copy()

    asd = adf[
        adf["Diagnosis"] == 1
    ].copy()

    print(
        f"\nFinal groups: HC={len(hc)} ASD={len(asd)}"
    )

    return hc, asd, adf, summ


# ==========================================================
# 9. INTER-INDIVIDUAL CV
# ==========================================================

def inter_individual_cv(
    group_df,
    region_list,
):

    """
    CV = population SD / absolute mean.

    Computed across individuals for each region.
    """

    rows = []

    for region in region_list:

        col = f"{region}_Adjusted"

        if col not in group_df.columns:
            continue

        values = pd.to_numeric(
            group_df[col],
            errors="coerce",
        ).dropna()

        if len(values) < 5:
            continue

        rows.append([

            region,

            len(values),

            values.mean(),

            values.std(ddof=0),

        ])

    table = pd.DataFrame(
        rows,
        columns=[
            "Region",
            "N",
            "Mean",
            "SD",
        ],
    )

    if table.empty:
        return table

    table["AbsMean"] = table["Mean"].abs()

    table["CV"] = (
        table["SD"]
        /
        table["AbsMean"].replace(0, np.nan)
    )

    cutoff = np.percentile(
        table["AbsMean"],
        PCTL,
    )

    table["Omitted"] = (

        (
            (table["AbsMean"] <= cutoff)
            &
            (table["AbsMean"] < MEAN_FLOOR)
        )

        |

        ~np.isfinite(table["CV"])

    )

    return table


# ==========================================================
# 10. INTER-REGIONAL CV + BOOTSTRAP
# ==========================================================

def inter_regional_analysis(
    cv_table,
    rng,
):

    """
    Inter-regional CV:
        SD(region means) / absolute mean(region means)

    Mean inter-individual CV:
        Mean of non-omitted regional CVs

    Ratio:
        Inter-regional CV / mean inter-individual CV

    Bootstrap:
        Resample inter-individual CVs 10,000 times.
    """

    keep = cv_table.loc[
        ~cv_table["Omitted"],
        "CV",
    ].to_numpy(float)

    means = cv_table[
        "Mean"
    ].to_numpy(float)

    output = dict(

        n_regions=len(cv_table),

        n_used=len(keep),

        inter_regional_cv=np.nan,

        mean_inter_individual_cv=np.nan,

        ratio=np.nan,

        p_boot=np.nan,

        significant=False,

        null=np.array([]),

    )

    if (
        len(keep) < 2
        or len(means) < 2
        or abs(means.mean()) < 1e-12
    ):

        return output

    inter_cv = (
        means.std(ddof=0)
        /
        abs(means.mean())
    )

    mean_ii = keep.mean()

    if not np.isfinite(mean_ii) or mean_ii <= 0:

        return output

    null = rng.choice(
        keep,
        size=(N_BOOT, len(keep)),
        replace=True,
    ).mean(axis=1)

    # Original paper-style empirical bootstrap p-value
    p = np.sum(
        null >= inter_cv
    ) / N_BOOT

    output.update(

        inter_regional_cv=inter_cv,

        mean_inter_individual_cv=mean_ii,

        ratio=inter_cv / mean_ii,

        p_boot=p,

        significant=bool(p < ALPHA),

        null=null,

    )

    return output


# ==========================================================
# 11. RUN PAPER ANALYSIS
# ==========================================================

def run_paper_analysis(
    hc,
    asd,
    network_cols,
    subcortical_regions,
    label,
):

    rng = np.random.default_rng(
        SEED
    )

    results = {}

    cv_tables = []

    summaries = []

    for group, group_df in [
        ("NT", hc),
        ("ASD", asd),
    ]:

        for region_type, region_list in [

            ("Cortex", network_cols),

            ("Subcortex", subcortical_regions),

        ]:

            table = inter_individual_cv(
                group_df,
                region_list,
            )

            res = inter_regional_analysis(
                table,
                rng,
            )

            results[
                (group, region_type)
            ] = (
                table,
                res,
            )

            tt = table.copy()

            tt.insert(
                0,
                "Region_Type",
                region_type,
            )

            tt.insert(
                0,
                "Group",
                group,
            )

            cv_tables.append(tt)

            summaries.append(dict(

                Analysis=label,

                Group=group,

                Region_Type=region_type,

                N_regions=res["n_regions"],

                N_regions_used=res["n_used"],

                Mean_inter_individual_CV=(
                    res["mean_inter_individual_cv"]
                ),

                Inter_regional_CV=(
                    res["inter_regional_cv"]
                ),

                Regional_to_population_ratio=(
                    res["ratio"]
                ),

                Bootstrap_p=res["p_boot"],

                Inter_regional_gt_inter_individual=(
                    res["significant"]
                ),

            ))

    cv_all = pd.concat(
        cv_tables,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(
        summaries
    )

    return (
        results,
        cv_all,
        summary_df,
    )


# ==========================================================
# 12. ASD vs HC COMPARISON
# ==========================================================

def paired_cv(
    cv_all,
    region_type,
):

    hc = cv_all[

        (cv_all.Group == "NT")

        &

        (cv_all.Region_Type == region_type)

        &

        (~cv_all.Omitted)

    ].set_index("Region")["CV"]

    asd = cv_all[

        (cv_all.Group == "ASD")

        &

        (cv_all.Region_Type == region_type)

        &

        (~cv_all.Omitted)

    ].set_index("Region")["CV"]

    common = hc.index.intersection(
        asd.index
    )

    return (

        list(common),

        hc.loc[common].to_numpy(float),

        asd.loc[common].to_numpy(float),

    )


def compare_cv_groups(
    cv_all,
    label,
):

    print(
        f"\n===== ASD vs NT inter-individual CV "
        f"({label}) | test = {GROUP_TEST} ====="
    )

    rows = []

    for region_type in [
        "Cortex",
        "Subcortex",
    ]:

        names, hc_values, asd_values = paired_cv(
            cv_all,
            region_type,
        )

        if len(hc_values) < 3:

            print(
                f"{region_type}: not enough regions"
            )

            rows.append(dict(

                Analysis=label,

                Region_Type=region_type,

                N_regions=len(hc_values),

                NT_mean_CV=np.nan,

                ASD_mean_CV=np.nan,

                Test=GROUP_TEST,

                Statistic=np.nan,

                p_value=np.nan,

                Result="Insufficient data",

            ))

            continue

        if GROUP_TEST == "wilcoxon":

            if np.allclose(
                hc_values,
                asd_values,
            ):

                statistic, p = np.nan, 1.0

            else:

                statistic, p = wilcoxon(
                    hc_values,
                    asd_values,
                    alternative="two-sided",
                )

        else:

            statistic, p = mannwhitneyu(
                hc_values,
                asd_values,
                alternative="two-sided",
            )

        result = (
            "SIGNIFICANT"
            if p < ALPHA
            else "NON-SIGNIFICANT"
        )

        print(

            f"{region_type:<10s} "

            f"HC mean CV={hc_values.mean():.5f} | "

            f"ASD mean CV={asd_values.mean():.5f} | "

            f"stat={statistic:.3f} | "

            f"p={p:.6f} | "

            f"{result}"

        )

        rows.append(dict(

            Analysis=label,

            Region_Type=region_type,

            N_regions=len(hc_values),

            HC_mean_CV=hc_values.mean(),

            ASD_mean_CV=asd_values.mean(),

            Test=GROUP_TEST,

            Statistic=statistic,

            p_value=p,

            Result=result,

        ))

    return pd.DataFrame(rows)


# ==========================================================
# 13. PLOT HELPER FUNCTIONS
# ==========================================================

def safe_kde(
    ax,
    values,
    label,
    color,
    linewidth=2,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if (
        len(values) >= 2
        and len(np.unique(values)) >= 2
    ):

        sns.kdeplot(

            values,

            ax=ax,

            label=label,

            color=color,

            linewidth=linewidth,

        )


def clean_axis(ax):

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


def hist_kde(
    ax,
    values,
    color="orange",
):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    kde_ok = (
        len(values) >= 2
        and len(np.unique(values)) >= 2
    )

    sns.histplot(

        values,

        bins=6,

        kde=kde_ok,

        stat="density",

        color=color,

        alpha=0.4,

        ax=ax,

    )


# ==========================================================
# 14. WITHIN-GROUP PLOT PANEL
# ==========================================================

def within_panel(
    ax,
    table,
    result,
    title,
):

    values = table.loc[
        ~table["Omitted"],
        "CV",
    ].to_numpy(float)

    if len(values):

        hist_kde(
            ax,
            values,
        )

        ax.axvline(

            np.mean(values),

            color="orange",

            linestyle="--",

            linewidth=2,

            label=(
                "Mean inter-individual CV = "
                f"{np.mean(values):.3f}"
            ),

        )

    star = ""

    if np.isfinite(
        result["inter_regional_cv"]
    ):

        ax.axvline(

            result["inter_regional_cv"],

            color="#B5338A",

            linestyle="--",

            linewidth=2,

            label=(

                "Inter-regional CV = "

                f"{result['inter_regional_cv']:.3f}\n"

                f"ratio = {result['ratio']:.2f} | boot p "

                +

                (
                    f"= {result['p_boot']:.4f}"

                    if result["p_boot"] > 0

                    else f"< {1 / N_BOOT:.4f}"
                )

            ),

        )

        star = (
            "  *"
            if result["significant"]
            else ""
        )

    ax.set_title(
        title + star
    )

    ax.set_xlabel(
        "Coefficient of Variation (inter-individual)"
    )

    ax.set_ylabel(
        "Probability Density"
    )

    ax.legend(
        fontsize=8,
        frameon=False,
    )


# ==========================================================
# 15. ORIGINAL HANSEN-STYLE 3x2 FIGURE
#     PDF ONLY
# ==========================================================

def hansen_combined_figure(

    results,

    cv_all,

    cmp_df,

    cov_txt,

    out_dir,

    fname_base,

    fig_title,

):

    """
    Original 3x2 layout:

    Row 1: Within HC
    Row 2: Within ASD
    Row 3: Between ASD vs HC

    Columns:
        Cortex
        Subcortex
    """

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 12),
    )

    fig.suptitle(

        f"{fig_title}\n"
        "Schaefer-400 (Yeo7 Cortex) + Tian S4 Subcortex "
        f"— {cov_txt} Adjusted\n"
        "(CV = SD / mean)",

        fontsize=15,

        fontweight="bold",

        y=1.02,

    )

    # ------------------------------------------------------
    # Within HC
    # ------------------------------------------------------

    within_panel(

        axes[0, 0],

        *results[("NT", "Cortex")],

        "Within NT – Cortex\n(Yeo 7 Networks)",

    )

    within_panel(

        axes[0, 1],

        *results[("NT", "Subcortex")],

        "Within NT – Subcortex\n(Tian S4 Bilateral Groups)",

    )

    # ------------------------------------------------------
    # Within ASD
    # ------------------------------------------------------

    within_panel(

        axes[1, 0],

        *results[("ASD", "Cortex")],

        "Within ASD – Cortex\n(Yeo 7 Networks)",

    )

    within_panel(

        axes[1, 1],

        *results[("ASD", "Subcortex")],

        "Within ASD – Subcortex\n(Tian S4 Bilateral Groups)",

    )

    # ------------------------------------------------------
    # Between ASD vs HC
    # ------------------------------------------------------

    for ax, region_type in [

        (axes[2, 0], "Cortex"),

        (axes[2, 1], "Subcortex"),

    ]:

        _, hc_values, asd_values = paired_cv(
            cv_all,
            region_type,
        )

        row = cmp_df[
            cmp_df.Region_Type == region_type
        ].iloc[0]

        if len(hc_values):

            safe_kde(

                ax,

                hc_values,

                f"NT (mean={np.mean(hc_values):.3f})",

                "blue",

            )

        if len(asd_values):

            safe_kde(

                ax,

                asd_values,

                f"ASD (mean={np.mean(asd_values):.3f})",

                "red",

            )

        ax.set_title(

            f"Between ASD vs NT – {region_type}\n"
            f"p = {row['p_value']:.4g} "
            f"({row['Result']})"

        )

        ax.set_xlabel(
            "Coefficient of Variation (inter-individual)"
        )

        ax.set_ylabel(
            "Probability Density"
        )

        if ax.get_legend_handles_labels()[0]:

            ax.legend(
                frameon=False,
            )

    # ------------------------------------------------------
    # Final formatting
    # ------------------------------------------------------

    for ax in axes.flat:

        clean_axis(ax)

    plt.tight_layout()

    # ------------------------------------------------------
    # SAVE PDF ONLY
    # ------------------------------------------------------

    pdf_path = os.path.join(
        out_dir,
        fname_base + ".pdf",
    )

    fig.savefig(

        pdf_path,

        format="pdf",

        dpi=300,

        bbox_inches="tight",

    )

    plt.close(fig)

    print(
        "\nPDF figure saved:",
        pdf_path,
    )


# ==========================================================
# 16. SAVE ANALYSIS OUTPUTS
# ==========================================================

def save_analysis_outputs(

    out_dir,

    tracer_name,

    cov_txt,

    adjustment_summary,

    adjusted_data,

    cv_all,

    summary,

    comparison,

    results,

):

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    # Covariate adjustment summary
    adjustment_summary.to_csv(

        os.path.join(
            out_dir,
            "Covariate_Adjustment_Summary.csv",
        ),

        index=False,

    )

    # Subject-level adjusted values
    adjusted_data.to_csv(

        os.path.join(
            out_dir,
            "SubjectLevel_CovariateAdjusted_Values.csv",
        ),

        index=False,

    )

    # Inter-individual CV
    cv_all.to_csv(

        os.path.join(
            out_dir,
            "Inter_individual_CV_per_region.csv",
        ),

        index=False,

    )

    # Inter-regional summary
    summary.to_csv(

        os.path.join(
            out_dir,
            "Inter_regional_vs_inter_individual_summary.csv",
        ),

        index=False,

    )

    # ASD vs HC comparison
    comparison.to_csv(

        os.path.join(
            out_dir,
            "ASD_vs_NT_CV_comparison.csv",
        ),

        index=False,

    )

    # Bootstrap null distributions
    null_rows = []

    for (group, region_type), (table, result) in results.items():

        null = result["null"]

        if len(null) == 0:
            continue

        for i, value in enumerate(null):

            null_rows.append({

                "Group": group,

                "Region_Type": region_type,

                "Bootstrap": i + 1,

                "Null_Mean_InterIndividual_CV": value,

            })

    if null_rows:

        pd.DataFrame(null_rows).to_csv(

            os.path.join(
                out_dir,
                "Bootstrap_Null_Distributions.csv",
            ),

            index=False,

        )

    # Text summary
    summary_path = os.path.join(
        out_dir,
        "Analysis_Summary.txt",
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "HANSEN-STYLE VARIABILITY ANALYSIS\n"
        )

        f.write("=" * 75 + "\n\n")

        f.write(
            f"Tracer: {tracer_name}\n"
        )

        f.write(
            f"Covariates: {cov_txt}\n"
        )

        f.write(
            f"Bootstrap resamples: {N_BOOT}\n"
        )

        f.write(
            f"Random seed: {SEED}\n"
        )

        f.write(
            f"Mean floor: {MEAN_FLOOR}\n"
        )

        f.write(
            f"Percentile threshold: {PCTL}\n"
        )

        f.write(
            f"Group comparison: {GROUP_TEST}\n\n"
        )

        f.write(
            "Covariate adjustment:\n"
        )

        f.write(
            "Region ~ Age + Sex + Site + FD\n"
        )

        f.write(
            "Diagnosis was not regressed out.\n\n"
        )

        f.write(
            "Inter-individual CV = SD / absolute mean\n"
        )

        f.write(
            "Inter-regional CV = SD(region means) / "
            "absolute mean(region means)\n"
        )

        f.write(
            "Ratio = Inter-regional CV / "
            "Mean inter-individual CV\n\n"
        )

        f.write(
            "Bootstrap p = proportion of bootstrap means "
            "greater than or equal to inter-regional CV.\n\n"
        )

        f.write(
            "INTER-REGIONAL SUMMARY\n"
        )

        f.write("-" * 75 + "\n")

        f.write(
            summary.to_string(index=False)
        )

        f.write(
            "\n\nASD VS NT COMPARISON\n"
        )

        f.write("-" * 75 + "\n")

        f.write(
            comparison.to_string(index=False)
        )

        f.write(
            "\n\nOMITTED REGIONS\n"
        )

        omitted = cv_all.loc[
            cv_all["Omitted"],
            ["Group", "Region_Type", "Region"],
        ]

        if len(omitted):

            f.write(
                omitted.to_string(index=False)
            )

        else:

            f.write("None\n")

    print(
        "All CSV and summary outputs saved:",
        out_dir,
    )


# ==========================================================
# 17. RUN ONE TRACER
# ==========================================================

def run_pipeline(
    tracer_name,
    filename,
):

    print("\n" + "=" * 90)

    print(
        f"STARTING {tracer_name} HANSEN-STYLE VARIABILITY ANALYSIS"
    )

    print("=" * 90)

    data_path = os.path.join(
        DATA_DIR,
        filename,
    )

    figs_dir = os.path.join(
        FIGS_BASE_DIR,
        tracer_name,
    )

    result_dir = os.path.join(
        RESULT_BASE_DIR,
        tracer_name,
        "paper_style_cv_FD",
    )

    os.makedirs(
        figs_dir,
        exist_ok=True,
    )

    os.makedirs(
        result_dir,
        exist_ok=True,
    )

    if not os.path.isfile(data_path):

        raise FileNotFoundError(
            f"Input file not found: {data_path}"
        )

    # ------------------------------------------------------
    # Load and prepare
    # ------------------------------------------------------

    (
        df,
        network_cols,
        subcortical_regions,
        network_mapping,
    ) = load_and_prepare_data(
        data_path,
        tracer_name,
    )

    # Save ROI mapping
    mapping_path = os.path.join(
        result_dir,
        "Network_ROI_Mapping.csv",
    )

    pd.DataFrame(
        network_mapping
    ).to_csv(
        mapping_path,
        index=False,
    )

    # ------------------------------------------------------
    # FD-adjusted analysis
    # ------------------------------------------------------

    use_fd = True

    tag = "FD"

    cov_txt = "Age + Sex + Site + FD"

    print(
        f"\nRunning {tag} analysis."
    )

    (
        hc,
        asd,
        adf,
        adjustment_summary,
    ) = adjust_for_covariates(

        df=df,

        network_cols=network_cols,

        subcortical_regions=subcortical_regions,

        use_fd=use_fd,

    )

    # ------------------------------------------------------
    # Main paper analysis
    # ------------------------------------------------------

    (
        results,
        cv_all,
        summary,
    ) = run_paper_analysis(

        hc=hc,

        asd=asd,

        network_cols=network_cols,

        subcortical_regions=subcortical_regions,

        label=tag,

    )

    # ------------------------------------------------------
    # ASD vs HC comparison
    # ------------------------------------------------------

    comparison = compare_cv_groups(
        cv_all,
        tag,
    )

    # ------------------------------------------------------
    # Save CSV and text outputs
    # ------------------------------------------------------

    save_analysis_outputs(

        out_dir=result_dir,

        tracer_name=tracer_name,

        cov_txt=cov_txt,

        adjustment_summary=adjustment_summary,

        adjusted_data=adf,

        cv_all=cv_all,

        summary=summary,

        comparison=comparison,

        results=results,

    )

    # ------------------------------------------------------
    # Print summary
    # ------------------------------------------------------

    print("\n" + "=" * 90)

    print(
        f"{tracer_name} PAPER-STYLE SUMMARY — {cov_txt}"
    )

    print("=" * 90)

    print(
        summary.drop(
            columns="Analysis"
        ).round(4).to_string(index=False)
    )

    print(
        "\nRatio > 1: varies MORE across regions "
        "than across individuals."
    )

    print(
        "Ratio < 1: varies MORE across individuals "
        "than across regions."
    )

    omitted = cv_all.loc[
        cv_all.Omitted,
        ["Group", "Region"],
    ]

    print(
        "\nOmitted unstable CV regions:"
    )

    print(
        omitted.values.tolist()
        if len(omitted)
        else "None"
    )

    # ------------------------------------------------------
    # Original combined figure - PDF only
    # ------------------------------------------------------

    fig_title = (
        f"Hansen-Style {TRACER_LABEL[tracer_name]} Variability (0.2)"
    )

    hansen_combined_figure(

        results=results,

        cv_all=cv_all,

        cmp_df=comparison,

        cov_txt=cov_txt,

        out_dir=figs_dir,

        fname_base=(
            f"Hansen_Variability_SchaeferTian_CV_{tag}"
        ),

        fig_title=fig_title,

    )

    print("\n" + "=" * 90)

    print(
        f"{tracer_name} ANALYSIS COMPLETED SUCCESSFULLY"
    )

    print("=" * 90)

    print(
        "Figure directory:",
        figs_dir,
    )

    print(
        "Result directory:",
        result_dir,
    )

    return {

        "tracer": tracer_name,

        "summary": summary,

        "comparison": comparison,

        "cv_all": cv_all,

        "figure_directory": figs_dir,

        "result_directory": result_dir,

    }


# ==========================================================
# 18. MAIN AUTOMATED GLU + GABA PIPELINE
# ==========================================================

def main():

    print("\n" + "=" * 90)

    print(
        "AUTOMATED GLU + GABA HANSEN-STYLE VARIABILITY PIPELINE"
    )

    print("=" * 90)

    print(
        "\nProject directory:",
        BASE_DIR,
    )

    print(
        "Input directory:",
        DATA_DIR,
    )

    print(
        "Figure directory:",
        FIGS_BASE_DIR,
    )

    print(
        "Result directory:",
        RESULT_BASE_DIR,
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
            f"Data folder does not exist: {DATA_DIR}"
        )

    # ------------------------------------------------------
    # Identify available input files
    # ------------------------------------------------------

    available = {}

    for tracer_name, filename in INPUT_FILES.items():

        input_path = os.path.join(
            DATA_DIR,
            filename,
        )

        if os.path.isfile(input_path):

            available[tracer_name] = filename

            print(
                f"\n[FOUND] {tracer_name}: {filename}"
            )

        else:

            print(
                f"\n[WARNING] {tracer_name} input not found:"
            )

            print(input_path)

    if not available:

        raise FileNotFoundError(
            "Neither GLU nor GABA input CSV was found. "
            "Check the data folder and filenames."
        )

    successful = []

    failed = []

    # ------------------------------------------------------
    # Process each tracer independently
    # ------------------------------------------------------

    for tracer_name, filename in available.items():

        try:

            output = run_pipeline(
                tracer_name,
                filename,
            )

            successful.append(
                tracer_name
            )

        except Exception as error:

            print("\n" + "=" * 90)

            print(
                f"[ERROR] {tracer_name} analysis failed."
            )

            print(
                str(error)
            )

            traceback.print_exc()

            failed.append(
                tracer_name
            )

    # ------------------------------------------------------
    # Final report
    # ------------------------------------------------------

    print("\n" + "=" * 90)

    print(
        "AUTOMATED PIPELINE FINAL REPORT"
    )

    print("=" * 90)

    print(
        "Successful datasets:",
        successful,
    )

    print(
        "Failed datasets:",
        failed,
    )

    print(
        "\nPDF figures saved under:",
        FIGS_BASE_DIR,
    )

    print(
        "\nCSV and text results saved under:",
        RESULT_BASE_DIR,
    )

    if not successful:

        raise RuntimeError(
            "Both GLU and GABA analyses failed. "
            "Review the error messages."
        )

    print(
        "\nPipeline execution completed."
    )


# ==========================================================
# 19. EXECUTION
# ==========================================================

if __name__ == "__main__":

    main()
