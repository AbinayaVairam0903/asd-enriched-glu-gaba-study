
#!/usr/bin/env python
# ============================================================
# ASD SOMMOTOR GLU/GABA AUTOMATED FIGURE AND TABLE PIPELINE
#
# Output:
#   figs/
#       ASD_SomMot_GLU_GABA_Multipanel_Figure.pdf
#
#   result/
#       Table1_SomMot_ROI_Results.csv
#       Table1_SomMot_ROI_Results.tex
#       Table2_Network_Level_Results.csv
#       Table2_Network_Level_Results.tex
#
# All input CSV files and the atlas NIfTI must be inside data/.
#
# This script reads existing analysis results.
# It does NOT rerun statistical models or BrainSMASH.
#
# Run:
#   python ASD_SomMot_GLU_GABA_figure_and_tables.py
# ============================================================

import os
import re
import warnings
import traceback

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from scipy import stats

import nibabel as nib
from nilearn import datasets, plotting, surface


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figs")
RESULT_DIR = os.path.join(BASE_DIR, "result")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Input CSV files
# ------------------------------------------------------------

NET_EFF_CSV = os.path.join(
    DATA_DIR,
    "Network_level_ASD_effects.csv"
)

ROI_CSV = os.path.join(
    DATA_DIR,
    "SomMot_77ROI_ASD_Effects.csv"
)

WIDE_CSV = os.path.join(
    DATA_DIR,
    "00_SomMot_77ROI_ASD_Effect_Maps.csv"
)

BS_CSV = os.path.join(
    DATA_DIR,
    "05_PRIMARY_BrainSMASH_Spatial_Convergence.csv"
)

MATCH_CSV = os.path.join(
    DATA_DIR,
    "02_SomMot_NIfTI_ROI_Matching.csv"
)

# ------------------------------------------------------------
# Atlas NIfTI
# ------------------------------------------------------------

ATLAS_PATH = os.path.join(
    DATA_DIR,
    "Schaefer2018_400Parcels_7Networks_order_"
    "Tian_Subcortex_S4_MNI152NLin6Asym_2mm.nii"
)

# ------------------------------------------------------------
# Output files
# ------------------------------------------------------------

OUT_NAME = "ASD_SomMot_GLU_GABA_Multipanel_Figure"

PDF_PATH = os.path.join(
    FIG_DIR,
    f"{OUT_NAME}.pdf"
)

TABLE1_CSV = os.path.join(
    RESULT_DIR,
    "Table1_SomMot_ROI_Results.csv"
)

TABLE1_TEX = os.path.join(
    RESULT_DIR,
    "Table1_SomMot_ROI_Results.tex"
)

TABLE2_CSV = os.path.join(
    RESULT_DIR,
    "Table2_Network_Level_Results.csv"
)

TABLE2_TEX = os.path.join(
    RESULT_DIR,
    "Table2_Network_Level_Results.tex"
)


# ============================================================
# 2. ANALYSIS SETTINGS
# ============================================================

TARGET = "SomMot"

NETWORKS = [
    "Vis",
    "SomMot",
    "DorsAttn",
    "SalVentAttn",
    "Limbic",
    "Cont",
    "Default"
]

MODS = ["GLU", "GABA"]

# Surface-map settings
BRAIN_SHARED_SCALE = True
BRAIN_ONLY_FDR = False

BRAIN_SURF_MESH = "fsaverage6"

BRAIN_DIV_CMAP = "RdBu_r"
BRAIN_ONE_CMAP_NEG = "YlOrRd_r"
BRAIN_ONE_CMAP_POS = "YlOrRd"

SURFACE_DPI = 300

# Figure settings
FIGURE_SIZE = (7.6, 5.6)

# Colors
COL = {
    "GLU": "#0072B2",
    "GABA": "#D55E00"
}

HEMI = {
    "LH": "#1B7F79",
    "RH": "#8E5BA8"
}

HILITE = "#F1F1F1"


# ============================================================
# 3. MATPLOTLIB STYLE
# ============================================================

mpl.rcParams.update({

    "font.family": "sans-serif",

    "font.sans-serif": [
        "Arial",
        "Helvetica",
        "DejaVu Sans"
    ],

    "font.size": 8,

    "axes.titlesize": 9,
    "axes.labelsize": 8.5,

    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,

    "legend.fontsize": 7.5,

    "axes.linewidth": 0.8,

    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,

    "xtick.major.size": 3,
    "ytick.major.size": 3,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": False,

    "legend.frameon": False,

    "figure.dpi": 110,
    "savefig.dpi": 600,

    "savefig.bbox": "tight",
    "savefig.transparent": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "svg.fonttype": "none",

    "mathtext.default": "regular"
})


# ============================================================
# 4. GENERAL HELPERS
# ============================================================

_ROI_RE = re.compile(
    r"^7Networks_(LH|RH)_([A-Za-z]+)_(.+)$"
)


def print_section(message):

    print("\n" + "=" * 65)
    print(message)
    print("=" * 65)


def check_file(path):

    if not os.path.isfile(path):

        raise FileNotFoundError(
            f"\nRequired input file not found:\n{path}"
        )

    return path


def remove_duplicate_columns(df, filename):

    """
    Remove duplicate column labels safely.

    Also handles pandas CSV headers such as:
        Modality
        Modality.1

    when the first Modality column already exists.
    """

    df = df.copy()

    # Remove exact duplicate column labels.
    df = df.loc[
        :,
        ~df.columns.duplicated(keep="first")
    ]

    # Remove automatically suffixed duplicate headers.
    # Example: Modality.1 when Modality already exists.
    columns_to_drop = []

    for col in df.columns:

        match = re.match(
            r"^(.*)\.\d+$",
            str(col)
        )

        if match:

            base = match.group(1)

            if base in df.columns:
                columns_to_drop.append(col)

    if columns_to_drop:

        df = df.drop(
            columns=columns_to_drop
        )

    if not df.columns.is_unique:

        raise ValueError(
            f"Duplicate column names remain in {filename}."
        )

    return df


def load_csv(path, index_col=None):

    check_file(path)

    name = os.path.basename(path)

    df = pd.read_csv(
        path,
        index_col=index_col
    )

    if index_col is None:

        df = remove_duplicate_columns(
            df,
            name
        )

    print(
        f"Loaded: {name} | shape={df.shape}"
    )

    return df


def require_columns(df, columns, filename):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"\nMissing required columns in {filename}:\n"
            f"{missing}\n"
            f"Available columns:\n{df.columns.tolist()}"
        )


def numeric_columns(df, columns, filename):

    for col in columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        if df[col].isna().any():

            raise ValueError(
                f"{filename}: column '{col}' contains "
                "missing or non-numeric values."
            )

    return df


def parse_roi(col):

    m = _ROI_RE.match(str(col))

    if m:

        return (
            m.group(1),
            m.group(2),
            m.group(3)
        )

    return None


def roi_hemi(col):

    p = parse_roi(col)

    return p[0] if p else None


def roi_num(col):

    p = parse_roi(col)

    if p is None:
        return None

    m = re.search(
        r"(\d+)$",
        p[2]
    )

    return int(m.group(1)) if m else None


def roi_label(col):

    p = parse_roi(col)

    if p:

        return f"{p[0]} {p[1]} {p[2]}"

    return str(col)


def roi_sort_key(col):

    number = roi_num(col)

    if number is None:
        number = 999999

    return (
        0 if roi_hemi(col) == "LH" else 1,
        number
    )


def roi_short(col):

    p = parse_roi(col)

    if p:

        return f"{p[0]}-{p[2]}"

    return str(col)


def stars(q):

    if q is None or not np.isfinite(q):
        return ""

    if q < 0.001:
        return "***"

    if q < 0.01:
        return "**"

    if q < 0.05:
        return "*"

    return ""


def fmt_beta_ci(b, lo, hi):

    return (
        f"{b:.4f} "
        f"[{lo:.4f}, {hi:.4f}]"
    )


def fmt_p(p):

    if pd.isna(p):
        return "NA"

    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_q(q):

    if pd.isna(q):
        return "NA"

    return "<0.001" if q < 0.001 else f"{q:.3f}"


def save_latex(table, path):

    try:

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                table.to_latex(
                    index=False,
                    escape=True
                )
            )

        print(
            f"Saved: {path}"
        )

    except ImportError:

        print(
            "LaTeX export skipped. "
            "Install jinja2 using: pip install jinja2"
        )


# ============================================================
# 5. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_and_validate_inputs():

    print_section(
        "STEP 1: LOADING AND VALIDATING INPUT FILES"
    )

    required_files = [
        NET_EFF_CSV,
        ROI_CSV,
        WIDE_CSV,
        BS_CSV,
        MATCH_CSV,
        ATLAS_PATH
    ]

    for path in required_files:
        check_file(path)

    print("\nAll required input files found.")

    # Load tables.
    net_eff = load_csv(NET_EFF_CSV)

    roi_tab = load_csv(ROI_CSV)

    wide_pub = load_csv(
        WIDE_CSV,
        index_col=0
    )

    bs_df = load_csv(BS_CSV)

    match_df = load_csv(MATCH_CSV)

    # --------------------------------------------------------
    # Network-level validation
    # --------------------------------------------------------

    require_columns(
        net_eff,
        [
            "Outcome",
            "Network",
            "beta",
            "lo",
            "hi",
            "p",
            "q",
            "N"
        ],
        os.path.basename(NET_EFF_CSV)
    )

    numeric_columns(
        net_eff,
        [
            "beta",
            "lo",
            "hi",
            "p",
            "q",
            "N"
        ],
        os.path.basename(NET_EFF_CSV)
    )

    net_eff["Outcome"] = (
        net_eff["Outcome"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    net_eff["Network"] = (
        net_eff["Network"]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # ROI-level validation
    # --------------------------------------------------------

    require_columns(
        roi_tab,
        [
            "ROI",
            "Modality",
            "ASD_beta",
            "CI_low",
            "CI_high",
            "SE",
            "p",
            "q",
            "FDR_sig",
            "Direction"
        ],
        os.path.basename(ROI_CSV)
    )

    numeric_columns(
        roi_tab,
        [
            "ASD_beta",
            "CI_low",
            "CI_high",
            "SE",
            "p",
            "q"
        ],
        os.path.basename(ROI_CSV)
    )

    roi_tab["ROI"] = (
        roi_tab["ROI"]
        .astype(str)
        .str.strip()
    )

    roi_tab["Modality"] = (
        roi_tab["Modality"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Convert FDR significance to boolean.
    roi_tab["FDR_sig"] = (
        roi_tab["FDR_sig"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin([
            "true",
            "1",
            "1.0",
            "yes"
        ])
    )

    # Check modality names.
    found_modalities = set(
        roi_tab["Modality"].unique()
    )

    if not set(MODS).issubset(found_modalities):

        raise ValueError(
            "ROI table must contain both GLU and GABA.\n"
            f"Found modalities: {found_modalities}"
        )

    # Check duplicate ROI/modality combinations.
    duplicated = roi_tab.duplicated(
        subset=["ROI", "Modality"],
        keep=False
    )

    if duplicated.any():

        duplicated_rows = roi_tab.loc[
            duplicated,
            ["ROI", "Modality"]
        ]

        raise ValueError(
            "Duplicate ROI/Modality combinations detected:\n"
            f"{duplicated_rows.to_string(index=False)}"
        )

    # --------------------------------------------------------
    # Wide map validation
    # --------------------------------------------------------

    require_columns(
        wide_pub,
        MODS,
        os.path.basename(WIDE_CSV)
    )

    wide_pub.index = (
        wide_pub.index
        .astype(str)
        .str.strip()
    )

    if wide_pub.index.duplicated().any():

        raise ValueError(
            "Duplicate ROI names found in wide-map CSV."
        )

    wide_pub = wide_pub[MODS].copy()

    for col in MODS:

        wide_pub[col] = pd.to_numeric(
            wide_pub[col],
            errors="coerce"
        )

    if wide_pub[MODS].isna().any().any():

        raise ValueError(
            "Wide-map GLU/GABA data contain missing "
            "or non-numeric values."
        )

    # --------------------------------------------------------
    # BrainSMASH validation
    # --------------------------------------------------------

    require_columns(
        bs_df,
        [
            "Observed_rho",
            "BrainSMASH_p_two_sided"
        ],
        os.path.basename(BS_CSV)
    )

    bs_df = numeric_columns(
        bs_df,
        [
            "Observed_rho",
            "BrainSMASH_p_two_sided"
        ],
        os.path.basename(BS_CSV)
    )

    if len(bs_df) < 1:

        raise ValueError(
            "BrainSMASH CSV contains no result rows."
        )

    # --------------------------------------------------------
    # ROI to NIfTI matching validation
    # --------------------------------------------------------

    require_columns(
        match_df,
        [
            "ROI",
            "NIfTI_Index"
        ],
        os.path.basename(MATCH_CSV)
    )

    match_df["ROI"] = (
        match_df["ROI"]
        .astype(str)
        .str.strip()
    )

    match_df["NIfTI_Index"] = pd.to_numeric(
        match_df["NIfTI_Index"],
        errors="coerce"
    )

    if match_df["NIfTI_Index"].isna().any():

        raise ValueError(
            "NIfTI_Index contains missing or non-numeric values."
        )

    match_df["NIfTI_Index"] = (
        match_df["NIfTI_Index"].astype(int)
    )

    if match_df["ROI"].duplicated().any():

        raise ValueError(
            "Duplicate ROI names found in atlas matching CSV."
        )

    ROI2IDX = dict(
        zip(
            match_df["ROI"],
            match_df["NIfTI_Index"]
        )
    )

    # --------------------------------------------------------
    # Cross-file ROI checks
    # --------------------------------------------------------

    roi_names = set(
        roi_tab["ROI"].unique()
    )

    wide_names = set(
        wide_pub.index
    )

    missing_wide = roi_names - wide_names

    if missing_wide:

        raise ValueError(
            "ROI table contains ROIs missing from wide-map CSV:\n"
            f"{sorted(missing_wide)}"
        )

    missing_match = roi_names - set(ROI2IDX)

    if missing_match:

        raise ValueError(
            "Some ROI names have no NIfTI index:\n"
            f"{sorted(missing_match)}"
        )

    for modality in MODS:

        n = (
            roi_tab["Modality"] == modality
        ).sum()

        print(
            f"{modality} ROI rows: {n}"
        )

    print("\nInput validation completed.")

    print(
        f"Network rows: {len(net_eff)}"
    )

    print(
        f"ROI rows: {len(roi_tab)}"
    )

    print(
        f"Wide-map ROIs: {len(wide_pub)}"
    )

    print(
        f"Atlas matching rows: {len(match_df)}"
    )

    print(
        f"BrainSMASH observed rho: "
        f"{bs_df['Observed_rho'].iloc[0]:.4f}"
    )

    print(
        f"BrainSMASH two-sided p: "
        f"{bs_df['BrainSMASH_p_two_sided'].iloc[0]:.4f}"
    )

    return (
        net_eff,
        roi_tab,
        wide_pub,
        bs_df,
        match_df,
        ROI2IDX
    )


# ============================================================
# 6. GENERATE RESULT TABLES
# ============================================================

def create_tables(net_eff, roi_tab):

    print_section(
        "STEP 2: CREATING RESULT TABLES"
    )

    # --------------------------------------------------------
    # TABLE 1: ROI-level results
    # --------------------------------------------------------

    t1 = roi_tab.copy()

    t1["Hemi"] = t1["ROI"].map(
        roi_hemi
    )

    t1["idx"] = t1["ROI"].map(
        lambda r: (
            roi_sort_key(r)[0] * 1000
            + roi_sort_key(r)[1]
        )
    )

    t1["β [95% CI]"] = [
        fmt_beta_ci(b, lo, hi)
        for b, lo, hi in zip(
            t1["ASD_beta"],
            t1["CI_low"],
            t1["CI_high"]
        )
    ]

    t1["p"] = t1["p"].map(
        fmt_p
    )

    t1["q (FDR)"] = t1["q"].map(
        fmt_q
    )

    t1["Parcel"] = t1["ROI"].map(
        roi_label
    )

    T1 = (
        t1.sort_values(
            ["Modality", "idx"]
        )
        [
            [
                "Modality",
                "Parcel",
                "β [95% CI]",
                "SE",
                "p",
                "q (FDR)",
                "Direction"
            ]
        ]
        .rename(
            columns={
                "Parcel": "Schaefer-400 parcel"
            }
        )
    )

    T1["SE"] = T1["SE"].map(
        lambda v: f"{v:.4f}"
    )

    T1.to_csv(
        TABLE1_CSV,
        index=False
    )

    print(
        f"Saved: {TABLE1_CSV}"
    )

    save_latex(
        T1,
        TABLE1_TEX
    )

    # --------------------------------------------------------
    # TABLE 2: Network-level results
    # --------------------------------------------------------

    t2 = net_eff.copy()

    t2["β [95% CI]"] = [
        fmt_beta_ci(b, lo, hi)
        for b, lo, hi in zip(
            t2["beta"],
            t2["lo"],
            t2["hi"]
        )
    ]

    t2["p"] = t2["p"].map(
        fmt_p
    )

    t2["q (FDR)"] = t2["q"].map(
        fmt_q
    )

    T2 = t2[
        [
            "Outcome",
            "Network",
            "N",
            "β [95% CI]",
            "p",
            "q (FDR)"
        ]
    ].copy()

    T2.to_csv(
        TABLE2_CSV,
        index=False
    )

    print(
        f"Saved: {TABLE2_CSV}"
    )

    save_latex(
        T2,
        TABLE2_TEX
    )

    print("\nTable 1 preview:")

    print(
        T1.head(10).to_string(index=False)
    )

    print("\nTable 2:")

    print(
        T2.to_string(index=False)
    )

    print(
        "\nBoth result tables generated successfully."
    )

    return T1, T2


# ============================================================
# 7. PANEL a: NETWORK-LEVEL FOREST PLOT
# ============================================================

def draw_net_effects(
    ax,
    net_eff,
    legend=True
):

    ypos = (
        np.arange(len(NETWORKS))[::-1]
        .astype(float)
    )

    target_index = NETWORKS.index(
        TARGET
    )

    ax.axhspan(
        ypos[target_index] - 0.5,
        ypos[target_index] + 0.5,
        color=HILITE,
        zorder=0,
        lw=0
    )

    ax.axvline(
        0,
        color="k",
        lw=0.8,
        ls="--",
        zorder=1
    )

    for outcome, offset in [
        ("GLU", 0.16),
        ("GABA", -0.16)
    ]:

        d = (
            net_eff[
                net_eff["Outcome"] == outcome
            ]
            .set_index("Network")
        )

        missing = set(NETWORKS) - set(d.index)

        if missing:

            raise ValueError(
                f"Network-level results missing networks "
                f"for {outcome}: {sorted(missing)}"
            )

        d = d.loc[NETWORKS]

        y = ypos + offset

        ax.errorbar(
            d["beta"],
            y,
            xerr=[
                d["beta"] - d["lo"],
                d["hi"] - d["beta"]
            ],
            fmt="none",
            ecolor=COL[outcome],
            elinewidth=1.3,
            capsize=2.2,
            zorder=2
        )

        ax.scatter(
            d["beta"],
            y,
            s=34,
            color=COL[outcome],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label=outcome
        )

        for yy, high, q in zip(
            y,
            d["hi"],
            d["q"]
        ):

            significance = stars(q)

            if significance:

                ax.annotate(
                    significance,
                    (high, yy),
                    xytext=(3, -2),
                    textcoords="offset points",
                    fontsize=9,
                    color=COL[outcome],
                    va="center"
                )

    ax.set_yticks(ypos)

    ax.set_yticklabels(
        NETWORKS
    )

    ax.set_xlabel(
        "ASD $-$ NT difference (β, 95% CI)"
    )

    if legend:

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=2,
            handletextpad=0.3,
            columnspacing=1.2
        )


# ============================================================
# 8. PANEL b: SOMMOTOR ROI CATERPILLAR
# ============================================================

def roi_legend_handles():

    return [

        Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=COL["GLU"],
            label="GLU"
        ),

        Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=COL["GABA"],
            label="GABA"
        ),

        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="k",
            mec="k",
            label="FDR q < 0.05"
        ),

        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="white",
            mec="k",
            label="n.s."
        )
    ]


def draw_roi_caterpillar(
    ax,
    roi_tab,
    legend=True
):

    order = (
        roi_tab[
            roi_tab["Modality"] == "GLU"
        ]
        .sort_values("ASD_beta")["ROI"]
        .tolist()
    )

    if len(order) == 0:

        raise ValueError(
            "No GLU ROI data available for panel b."
        )

    x = np.arange(
        len(order)
    )

    ax.axhline(
        0,
        color="k",
        lw=0.8,
        ls="--",
        zorder=1
    )

    for outcome in MODS:

        d = (
            roi_tab[
                roi_tab["Modality"] == outcome
            ]
            .set_index("ROI")
        )

        missing = set(order) - set(d.index)

        if missing:

            raise ValueError(
                f"{outcome} is missing ROIs required "
                f"for panel b: {sorted(missing)}"
            )

        d = d.loc[order]

        ax.fill_between(
            x,
            d["CI_low"].values,
            d["CI_high"].values,
            color=COL[outcome],
            alpha=0.18,
            lw=0,
            zorder=1
        )

        ax.plot(
            x,
            d["ASD_beta"].values,
            color=COL[outcome],
            lw=1.0,
            zorder=3
        )

        sig = d["FDR_sig"].values.astype(bool)

        beta = d["ASD_beta"].values

        ax.scatter(
            x[sig],
            beta[sig],
            s=9,
            color=COL[outcome],
            zorder=4
        )

        ax.scatter(
            x[~sig],
            beta[~sig],
            s=9,
            facecolor="white",
            edgecolor=COL[outcome],
            linewidth=0.7,
            zorder=4
        )

    ax.set_xlim(
        -1,
        len(order)
    )

    ax.set_xlabel(
        f"{TARGET} parcels, ranked by GLU effect"
    )

    ax.set_ylabel(
        "ASD $-$ NT (β, 95% CI)"
    )

    if legend:

        ax.legend(
            handles=roi_legend_handles(),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=2,
            handletextpad=0.3,
            columnspacing=1.0
        )


# ============================================================
# 9. PANEL c: GLU x GABA SPATIAL CONVERGENCE
# ============================================================

def draw_scatter(
    ax,
    wide_pub,
    bs_df,
    label_top=8
):

    x = wide_pub["GLU"].values
    y = wide_pub["GABA"].values

    rho = float(
        bs_df["Observed_rho"].iloc[0]
    )

    p_smash = float(
        bs_df["BrainSMASH_p_two_sided"].iloc[0]
    )

    n = len(x)

    if n < 3:

        raise ValueError(
            "At least three ROIs are required for panel c."
        )

    # OLS line and 95% confidence band.
    # Spearman rho remains the reported association statistic.

    slope, intercept = np.polyfit(
        x,
        y,
        1
    )

    xs = np.linspace(
        x.min(),
        x.max(),
        200
    )

    yhat = (
        slope * xs + intercept
    )

    residuals = (
        y - (slope * x + intercept)
    )

    s_err = np.sqrt(
        np.sum(residuals ** 2) / (n - 2)
    )

    tcrit = stats.t.ppf(
        0.975,
        n - 2
    )

    se_fit = s_err * np.sqrt(
        1 / n
        + (xs - x.mean()) ** 2
        / np.sum((x - x.mean()) ** 2)
    )

    ax.fill_between(
        xs,
        yhat - tcrit * se_fit,
        yhat + tcrit * se_fit,
        color="#B0B0B0",
        alpha=0.35,
        lw=0,
        zorder=1
    )

    ax.plot(
        xs,
        yhat,
        color="#333333",
        lw=1.4,
        zorder=2
    )

    hemi = np.array([
        roi_hemi(r)
        for r in wide_pub.index
    ])

    for h in ["LH", "RH"]:

        mask = hemi == h

        ax.scatter(
            x[mask],
            y[mask],
            s=22,
            color=HEMI[h],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
            label=f"{h} (n={mask.sum()})"
        )

    # Label the most extreme parcels.
    if label_top:

        sx = np.std(x)
        sy = np.std(y)

        if sx > 0 and sy > 0:

            z = (
                np.abs((x - x.mean()) / sx)
                + np.abs((y - y.mean()) / sy)
            )

            top = np.argsort(z)[::-1][
                :min(label_top, n)
            ]

            try:

                from adjustText import adjust_text

                texts = [

                    ax.text(
                        x[i],
                        y[i],
                        roi_short(wide_pub.index[i]),
                        fontsize=6.3
                    )

                    for i in top
                ]

                adjust_text(
                    texts,
                    ax=ax,
                    arrowprops=dict(
                        arrowstyle="-",
                        lw=0.4,
                        color="gray"
                    )
                )

            except ImportError:

                for i in top:

                    ax.annotate(
                        roi_short(wide_pub.index[i]),
                        (x[i], y[i]),
                        fontsize=6.3,
                        xytext=(3, 3),
                        textcoords="offset points"
                    )

    ax.set_xlabel(
        "GLU ASD effect (β)"
    )

    ax.set_ylabel(
        "GABA ASD effect (β)"
    )

    ax.legend(
        loc="upper left",
        handletextpad=0.2
    )

    ypos_t, va_t = (
        (0.04, "bottom")
        if rho >= 0
        else (0.96, "top")
    )

    ax.text(
        0.97,
        ypos_t,

        f"Spearman ρ = {rho:.2f}\n"
        f"$p_{{BrainSMASH}}$ = {p_smash:.3f}\n"
        f"n = {n} ROIs",

        transform=ax.transAxes,
        va=va_t,
        ha="right",
        fontsize=7.5,

        bbox=dict(
            fc="white",
            ec="none",
            alpha=0.8,
            pad=1.5
        )
    )


# ============================================================
# 10. PANEL d: ROI BETAS -> NIFTI -> FSAVERAGE SURFACE
# ============================================================

def prepare_surface_data(
    roi_tab,
    ROI2IDX
):

    print(
        "\nPreparing ROI effect maps..."
    )

    atlas_img = nib.load(
        check_file(ATLAS_PATH)
    )

    atlas_vol = np.rint(
        np.asarray(
            atlas_img.get_fdata()
        )
    ).astype(int)

    if atlas_vol.ndim == 4:

        atlas_vol = atlas_vol[..., 0]

    def paint(values):

        out = np.zeros(
            atlas_vol.shape,
            dtype=np.float32
        )

        for idx, value in values.items():

            out[atlas_vol == int(idx)] = float(
                value
            )

        return nib.Nifti1Image(
            out,
            atlas_img.affine
        )

    rt = roi_tab.copy()

    rt["atlas_idx"] = rt["ROI"].map(
        ROI2IDX
    )

    if rt["atlas_idx"].isna().any():

        raise ValueError(
            "Some ROIs have no NIfTI index. "
            "Check the atlas matching CSV."
        )

    rt["atlas_idx"] = (
        rt["atlas_idx"].astype(int)
    )

    BETA_IMG = {}
    SIG_IMG = {}

    for outcome in MODS:

        d = rt[
            rt["Modality"] == outcome
        ]

        BETA_IMG[outcome] = paint(
            dict(
                zip(
                    d["atlas_idx"],
                    d["ASD_beta"]
                )
            )
        )

        SIG_IMG[outcome] = paint(
            dict(
                zip(
                    d.loc[
                        d["FDR_sig"],
                        "atlas_idx"
                    ],
                    d.loc[
                        d["FDR_sig"],
                        "ASD_beta"
                    ]
                )
            )
        )

    print(
        "ROI effect maps prepared."
    )

    return (
        atlas_img,
        atlas_vol,
        rt,
        BETA_IMG,
        SIG_IMG
    )


def create_surface_maps(
    roi_tab,
    ROI2IDX
):

    print(
        "\nLoading atlas and fsaverage surface..."
    )

    (
        atlas_img,
        atlas_vol,
        rt,
        BETA_IMG,
        SIG_IMG
    ) = prepare_surface_data(
        roi_tab,
        ROI2IDX
    )

    # --------------------------------------------------------
    # Color scale
    # --------------------------------------------------------

    allb = rt["ASD_beta"].values

    all_neg = bool(
        (allb < 0).all()
    )

    all_pos = bool(
        (allb > 0).all()
    )

    def ceil3(v):

        return float(
            np.ceil(v * 1000) / 1000
        )

    def scale_cfg(outcome):

        if BRAIN_SHARED_SCALE:

            selected = allb

        else:

            selected = rt.loc[
                rt["Modality"] == outcome,
                "ASD_beta"
            ].values

        vabs = ceil3(
            np.nanmax(
                np.abs(selected)
            )
        )

        if vabs == 0:
            vabs = 0.001

        if all_neg:

            return dict(
                cmap=BRAIN_ONE_CMAP_NEG,
                vmin=-vabs,
                vmax=0.0,
                sym=False
            )

        if all_pos:

            return dict(
                cmap=BRAIN_ONE_CMAP_POS,
                vmin=0.0,
                vmax=vabs,
                sym=False
            )

        return dict(
            cmap=BRAIN_DIV_CMAP,
            vmin=-vabs,
            vmax=vabs,
            sym=True
        )

    def eff_img(outcome):

        if BRAIN_ONLY_FDR:

            return SIG_IMG[outcome]

        return BETA_IMG[outcome]

    # --------------------------------------------------------
    # Load fsaverage
    # --------------------------------------------------------

    try:

        FS_MESH = BRAIN_SURF_MESH

        FS = datasets.load_fsaverage(
            FS_MESH
        )

    except Exception as e:

        print(
            f"Could not load {BRAIN_SURF_MESH}: "
            f"{str(e)[:120]}"
        )

        print(
            "Falling back to fsaverage5."
        )

        FS_MESH = "fsaverage5"

        FS = datasets.load_fsaverage(
            FS_MESH
        )

    # Sulcal background.
    FS_BG = datasets.load_fsaverage_data(
        mesh=FS_MESH,
        mesh_type="inflated",
        data_type="sulcal"
    )

    # --------------------------------------------------------
    # Project volume to surface
    # --------------------------------------------------------

    def to_surf(img):

        for interp in [
            "nearest_most_frequent",
            "nearest"
        ]:

            try:

                return surface.SurfaceImage.from_volume(
                    mesh=FS["pial"],
                    volume_img=img,
                    inner_mesh=FS["white_matter"],
                    interpolation=interp
                )

            except ValueError:

                continue

        raise RuntimeError(
            "Could not project the volume to the surface."
        )

    SURF = {}

    for outcome in MODS:

        print(
            f"Projecting {outcome} map to surface..."
        )

        SURF[outcome] = to_surf(
            eff_img(outcome)
        )

    SURF_VIEWS = [
        ("left", "lateral"),
        ("right", "lateral"),
        ("left", "medial"),
        ("right", "medial")
    ]

    THR = 1e-8

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------

    def add_cbar(
        fig,
        cax,
        outcome,
        label=None,
        orientation="vertical"
    ):

        c = scale_cfg(
            outcome
        )

        sm = cm.ScalarMappable(
            norm=Normalize(
                c["vmin"],
                c["vmax"]
            ),
            cmap=c["cmap"]
        )

        cb = fig.colorbar(
            sm,
            cax=cax,
            orientation=orientation
        )

        cb.set_label(
            label or f"{outcome} ASD $-$ NT (β)",
            fontsize=7.5
        )

        cb.outline.set_visible(False)

        cb.ax.tick_params(
            labelsize=7,
            length=2
        )

        cb.locator = mpl.ticker.MaxNLocator(
            4
        )

        cb.update_ticks()

        return cb

    # --------------------------------------------------------
    # Render one surface view
    # --------------------------------------------------------

    def render_surf(
        simg,
        hemi,
        view,
        outcome,
        dpi=SURFACE_DPI
    ):

        f = plt.figure(
            figsize=(3.0, 2.4),
            dpi=dpi
        )

        ax3 = f.add_subplot(
            1,
            1,
            1,
            projection="3d"
        )

        c = scale_cfg(
            outcome
        )

        kw = dict(
            cmap=c["cmap"],
            vmin=c["vmin"],
            vmax=c["vmax"],
            symmetric_cbar=c["sym"]
        )

        # IMPORTANT:
        # No "darkness" argument is passed.
        # This is compatible with Nilearn versions
        # that do not support that parameter.

        plotting.plot_surf_stat_map(

            surf_mesh=FS["inflated"],

            stat_map=simg,

            hemi=hemi,

            view=view,

            bg_map=FS_BG,

            threshold=THR,

            colorbar=False,

            axes=ax3,

            figure=f,

            engine="matplotlib",

            **kw
        )

        f.patch.set_alpha(0)

        ax3.patch.set_alpha(0)

        f.canvas.draw()

        arr = np.asarray(
            f.canvas.buffer_rgba()
        ).copy()

        plt.close(f)

        return arr

    # --------------------------------------------------------
    # Place surface image in figure axis
    # --------------------------------------------------------

    def surf_panel(
        ax,
        simg,
        hemi,
        view,
        outcome
    ):

        arr = render_surf(
            simg,
            hemi,
            view,
            outcome
        )

        h, w = arr.shape[:2]

        my = int(0.07 * h)
        mx = int(0.10 * w)

        ax.imshow(
            arr[
                my:h - my,
                mx:w - mx
            ],
            interpolation="lanczos"
        )

        ax.axis("off")

    return (
        SURF,
        SURF_VIEWS,
        scale_cfg,
        add_cbar,
        surf_panel
    )


# ============================================================
# 11. FIGURE PANEL LETTERS
# ============================================================

def add_panel_letter(
    ax,
    label,
    dx,
    dy=1.06
):

    ax.text(
        dx,
        dy,
        label,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        va="bottom",
        ha="left"
    )


# ============================================================
# 12. CREATE MULTI-PANEL FIGURE
# ============================================================

def make_multipanel_figure(
    net_eff,
    roi_tab,
    wide_pub,
    bs_df,
    ROI2IDX
):

    print_section(
        "STEP 3: CREATING MULTI-PANEL FIGURE"
    )

    print(
        "Preparing surface maps and figure panels..."
    )

    (
        SURF,
        SURF_VIEWS,
        scale_cfg,
        add_cbar,
        surf_panel
    ) = create_surface_maps(
        roi_tab,
        ROI2IDX
    )

    fig = plt.figure(
        figsize=FIGURE_SIZE
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1, 1.7],
        hspace=0.42,
        wspace=0.62
    )

    # --------------------------------------------------------
    # PANEL a
    # --------------------------------------------------------

    axA = fig.add_subplot(
        gs[0, 0]
    )

    draw_net_effects(
        axA,
        net_eff,
        legend=False
    )

    axA.legend(
        loc="upper left",
        bbox_to_anchor=(1.04, 1.0),
        handletextpad=0.3
    )

    add_panel_letter(
        axA,
        "a",
        dx=-0.42
    )

    # --------------------------------------------------------
    # PANEL b
    # --------------------------------------------------------

    axB = fig.add_subplot(
        gs[0, 1]
    )

    draw_roi_caterpillar(
        axB,
        roi_tab,
        legend=False
    )

    axB.legend(
        handles=roi_legend_handles()[2:],
        loc="lower right",
        handletextpad=0.3,
        fontsize=6.5
    )

    add_panel_letter(
        axB,
        "b",
        dx=-0.11
    )

    # --------------------------------------------------------
    # PANEL c
    # --------------------------------------------------------

    axC = fig.add_subplot(
        gs[1, 0]
    )

    draw_scatter(
        axC,
        wide_pub,
        bs_df
    )

    add_panel_letter(
        axC,
        "c",
        dx=-0.30
    )

    # --------------------------------------------------------
    # PANEL d: SURFACE MAPS
    # --------------------------------------------------------

    subD = gs[1, 1].subgridspec(

        2,
        5,

        width_ratios=[
            1,
            1,
            1,
            1,
            0.05
        ],

        hspace=0.02,

        wspace=0.0
    )

    titles = [
        "Left lateral",
        "Right lateral",
        "Left medial",
        "Right medial"
    ]

    axD0 = None

    for r, outcome in enumerate(MODS):

        for k, (hemi, view) in enumerate(
            SURF_VIEWS
        ):

            ax = fig.add_subplot(
                subD[r, k]
            )

            surf_panel(
                ax,
                SURF[outcome],
                hemi,
                view,
                outcome
            )

            if axD0 is None:

                axD0 = ax

            if r == 0:

                ax.set_title(
                    titles[k],
                    fontsize=8,
                    pad=2
                )

            if k == 0:

                ax.text(
                    -0.02,
                    0.5,
                    outcome,
                    transform=ax.transAxes,
                    rotation=90,
                    fontsize=8,
                    fontweight="bold",
                    color=COL[outcome],
                    va="center",
                    ha="right"
                )

        # Colorbar for each modality.
        cax = fig.add_subplot(
            subD[r, 4]
        )

        cax.set_position(
            cax.get_position().shrunk(
                1.0,
                0.6
            )
        )

        add_cbar(
            fig,
            cax,
            outcome
        )

    add_panel_letter(
        axD0,
        "d",
        dx=-0.10,
        dy=1.30
    )

    # --------------------------------------------------------
    # Save PDF only
    # --------------------------------------------------------

    os.makedirs(
        FIG_DIR,
        exist_ok=True
    )

    fig.savefig(
        PDF_PATH,
        format="pdf",
        bbox_inches="tight",
        dpi=600
    )

    plt.close(fig)

    print(
        f"\nPDF figure saved successfully:\n{PDF_PATH}"
    )

    return PDF_PATH


# ============================================================
# 13. MAIN AUTOMATED PIPELINE
# ============================================================

def main():

    print_section(
        "ASD SOMMOTOR GLU/GABA AUTOMATED PIPELINE"
    )

    print(
        f"Project folder : {BASE_DIR}"
    )

    print(
        f"Input folder   : {DATA_DIR}"
    )

    print(
        f"Figure folder  : {FIG_DIR}"
    )

    print(
        f"Results folder : {RESULT_DIR}"
    )

    try:

        # STEP 1: Load and validate data.
        (
            net_eff,
            roi_tab,
            wide_pub,
            bs_df,
            match_df,
            ROI2IDX
        ) = load_and_validate_inputs()

        # STEP 2: Generate result tables.
        T1, T2 = create_tables(
            net_eff,
            roi_tab
        )

        # STEP 3: Generate figure.
        pdf_path = make_multipanel_figure(
            net_eff,
            roi_tab,
            wide_pub,
            bs_df,
            ROI2IDX
        )

        # ----------------------------------------------------
        # FINAL SUMMARY
        # ----------------------------------------------------

        print_section(
            "PIPELINE COMPLETED SUCCESSFULLY"
        )

        print("\nGenerated outputs:")

        print("\nFIGURE:")

        print(
            f"  {pdf_path}"
        )

        print("\nRESULT TABLES:")

        print(
            f"  {TABLE1_CSV}"
        )

        print(
            f"  {TABLE1_TEX}"
        )

        print(
            f"  {TABLE2_CSV}"
        )

        print(
            f"  {TABLE2_TEX}"
        )

        print("\nOutput summary:")

        print(
            f"  ROI table rows     : {len(T1)}"
        )

        print(
            f"  Network table rows : {len(T2)}"
        )

        print(
            f"  Wide-map ROIs      : {len(wide_pub)}"
        )

        print(
            f"  Atlas matches      : {len(ROI2IDX)}"
        )

        print(
            "\nAll requested outputs were generated."
        )

    except Exception as e:

        print_section(
            "PIPELINE FAILED"
        )

        print(
            f"\nError: {e}"
        )

        print("\nFull traceback:")

        traceback.print_exc()

        print(
            "\nPlease check the error message and input files."
        )

        raise


# ============================================================
# 14. RUN
# ============================================================

if __name__ == "__main__":

    main()
