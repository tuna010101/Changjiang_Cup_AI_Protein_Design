#!/usr/bin/env python3
"""GitHub flagship figures fig1–fig4 for the IL-7Rα minibinder portfolio.

CPU only. Reads leaderboards, surface-evolution summaries and experimental PDBs.
Writes PNG (300 dpi) and vector PDF. Does not write amino-acid sequences, and
does not touch fig5, master_ranked_v3.csv, scripts/16 or scripts/19.

Re-run after P1 (5-seed ESM, AF2-IG, OpenMM) finishes; optional files are
picked up automatically when they appear.

    CUDA_VISIBLE_DEVICES="" /root/autodl-tmp/changjiang/envs/bindcraft/bin/python \
        /root/autodl-tmp/changjiang/runs/portfolio_nov30/scripts/build_github_figures.py
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import f4p_style
from f4p_style import F4P
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from PIL import Image

ROOT = Path("/root/autodl-tmp/changjiang")
V2_ASSETS = ROOT / "runs" / "portfolio_nov30" / "pymol_renders" / "v2_assets"
THUMBS_DIR = ROOT / "runs" / "portfolio_nov30" / "pymol_renders" / "thumbs"


def _crop_rgb(path: Path, pad: int = 5) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    if "thumbs" in str(path) and arr.shape[0] > 24 and arr.shape[1] > 24:
        arr = arr[8:-8, 8:-8]
    mask = np.any(arr < 248, axis=2)
    if not mask.any():
        return arr
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def _add_3d_card(ax, path: Path, box_ax: tuple[float, float, float, float], label: str, edge_col: str, txt_col: str | None = None) -> None:
    if not path.exists():
        return
    x0, y0, w, h = box_ax
    card = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.020",
        transform=ax.transAxes,
        facecolor=(1.0, 1.0, 1.0, 0.94),
        edgecolor=edge_col,
        linewidth=1.0,
        zorder=7,
        clip_on=False,
    )
    ax.add_patch(card)
    ins = ax.inset_axes([x0 + 0.010, y0 + 0.075, w - 0.020, h - 0.088], zorder=8)
    ins.imshow(_crop_rgb(path, pad=4), interpolation="lanczos")
    ins.axis("off")
    ax.text(
        x0 + 0.5 * w, y0 + 0.016, label,
        transform=ax.transAxes, fontsize=8.0, fontweight="bold",
        color=txt_col or edge_col, ha="center", va="bottom", zorder=9, clip_on=False,
    )
OUT = ROOT / "docs" / "figures"
SUPP = OUT / "supplementary"
GALLERY = ROOT / "docs" / "04_VISUALIZATION_GALLERY.md"
STATS_PATH = OUT / "figure_build_stats.json"
V4 = ROOT / "runs" / "leaderboard_v4_readonly" / "master_joined_v4.csv"
MANIFEST = ROOT / "runs" / "portfolio_nov30" / "manifest_51.tsv"
LIT = ROOT / "runs" / "literature_ipsae_repro" / "esmfold2_summary.csv"
GATES = ROOT / "runs" / "literature_read" / "top100_backbone_gates.tsv"
PDB_DIR = ROOT / "runs" / "portfolio_nov30" / "multi_pdb_panel" / "pdbs"
AF2IG = ROOT / "runs" / "portfolio_nov30" / "p1_af2ig" / "af2ig_summary.csv"
FUNNEL = ROOT / "runs" / "portfolio_nov30" / "funnel_report.tsv"
AF2IG_TRUE = ROOT / "runs" / "portfolio_nov30" / "p1_af2ig_true_ig" / "af2ig_true_summary.csv"
LANDMARKS = (1, 6, 42, 16, 2, 47, 26)
D1_LO, D1_HI = 17, 109
D2_LO, D2_HI = 110, 209
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

AA_LEAK = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{40,}")

# Okabe–Ito, plus one extra dark magenta so nine curves stay distinguishable.
OKABE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "wine": "#882255",
}
LENGTH_BINS = ["≤70", "71–80", "81–90", "≥91"]
LENGTH_COLOR = {
    "≤70": "#0F4D92",
    "71–80": "#3775BA",
    "81–90": "#009E73",
    "≥91": "#D9822B",
}
CMAP_SCORE = LinearSegmentedColormap.from_list(
    "f4p_score", ["#7FB3D5", "#2874A6", "#0B2545"]
)
CMAP_RMSD = LinearSegmentedColormap.from_list(
    "f4p_rmsd", ["#0F4D92", "#009E73", "#E69F00", "#B64342"]
)
ROUTE_ORDER = [
    "PXDesign",
    "Mosaic-Boltz2",
    "BindCraft",
    "Directed Evo",
    "Mosaic-Protenix",
    "RFdiffusion3",
]
FOCUS_CLUSTERS = (211, 41, 74, 145, 24)
EPI = (31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193)
HOT = (58, 80, 139)
GLYCANS = (29, 45, 131, 162)
FULL_LO, FULL_HI = 17, 209
CONFORMERS = [
    ("3DI3_B_WT_I66", "3DI3_B_WT_I66.pdb", "B", 0),
    ("3DI2_B", "3DI2.pdb", "B", 0),
    ("3DI2_D", "3DI2.pdb", "D", 0),
    ("3UP1_A", "3UP1.pdb", "A", 0),
    ("3UP1_B", "3UP1.pdb", "B", 0),
    ("5J11_B", "5J11.pdb", "B", -20),
    ("7OPB_A", "7OPB.pdb", "A", -20),
    ("6P50_C", "6P50.pdb", "C", 0),
    ("6P67_G", "6P67.pdb", "G", 0),
]
CONF_COLOR = {
    "3DI2_B": "#3775BA",
    "3DI2_D": "#60A5FA",
    "3UP1_A": "#0D9488",
    "3UP1_B": "#D95F02",
    "5J11_B": "#8856A7",
    "7OPB_A": "#0F4D92",
    "6P50_C": "#64748B",
    "6P67_G": "#009E73",
}
AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE",
}


def configure_style() -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.titlesize"] = 12.6
    plt.rcParams["axes.labelsize"] = 11.4
    plt.rcParams["xtick.labelsize"] = 9.6
    plt.rcParams["ytick.labelsize"] = 9.6
    plt.rcParams["legend.fontsize"] = 9.0
    plt.rcParams["figure.dpi"] = 120


def despine(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"])
    ax.set_axisbelow(True)
    ax.grid(grid, color="#E2E8F0", alpha=0.65, linewidth=0.65, zorder=0)


def save_fig(fig, stem: str, directory: Path | None = None) -> dict:
    out = SUPP if directory is None else directory
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{stem}.png"
    pdf = out / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return {
        "png": str(png.relative_to(ROOT)),
        "pdf": str(pdf.relative_to(ROOT)),
        "png_bytes": png.stat().st_size,
        "pdf_bytes": pdf.stat().st_size,
    }


def assert_no_leak(text: str, where: str) -> None:
    if AA_LEAK.search(text):
        raise RuntimeError(f"amino-acid string leaked into {where}")


def assert_figure_clean(fig, where: str) -> None:
    """Reject Chinese copy and any figure-level footer / caption text."""
    if fig.texts:
        preview = " | ".join(t.get_text() for t in fig.texts)
        raise RuntimeError(f"figure-level text is not allowed in {where}: {preview}")
    chunks = []
    for artist in fig.findobj(lambda obj: obj.__class__.__name__ in {"Text", "Annotation"}):
        chunks.append(artist.get_text())
    blob = "\n".join(chunks)
    if CJK_RE.search(blob):
        raise RuntimeError(f"Chinese text in {where}")
    assert_no_leak(blob, where)


def panel_label(ax, letter: str, title: str | None = None, x_let: float = -0.095, x_tit: float = -0.015, y: float = 1.075) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.5, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=10,
    )
    if title:
        ax.text(
            x_tit, y, title,
            transform=ax.transAxes, fontsize=12.6, fontweight="bold",
            color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=10,
        )


def length_bin(length: int) -> str:
    if length <= 70:
        return "≤70"
    if length <= 80:
        return "71–80"
    if length <= 90:
        return "81–90"
    return "≥91"


def route_family(route: str) -> str:
    text = str(route)
    low = text.lower()
    if "rfd" in low:
        return "RFdiffusion3"
    if text.startswith("PXDesign"):
        return "PXDesign"
    if low.startswith("bindcraft"):
        return "BindCraft"
    if text.startswith("Mosaic-Boltz"):
        return "Mosaic-Boltz2"
    if text.startswith("Mosaic-Protenix"):
        return "Mosaic-Protenix"
    if text.startswith("Directed"):
        return "Directed Evo"
    return text


def portfolio_family(route: str, origin: str) -> str:
    family = route_family(route)
    if family in ROUTE_ORDER:
        return family
    if str(origin) in ROUTE_ORDER:
        return str(origin)
    if "rfd" in str(route).lower() or str(origin) == "Other":
        return "RFdiffusion3"
    return str(origin)


def literature_source(design_id: str) -> str:
    if design_id.startswith("PXDesign"):
        return "PXDesign"
    if design_id.startswith("AlphaProteo"):
        return "AlphaProteo"
    if design_id.startswith("Cao2022"):
        return "Cao 2022"
    if design_id.startswith("IL7Ra_binder_design"):
        return "RFdiffusion"
    return "Other"


def fnum(value, digits=4) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    return float(text)


def load_v4() -> pd.DataFrame:
    cols = [
        "design_id",
        "route",
        "length",
        "cluster_id",
        "esmfold2_ipsae",
        "v4_ptx_min",
        "v4_btz_min",
        "v4_chai1_iptm_final",
        "newly_unlocked",
        "pass_strict_clean_4m",
    ]
    df = pd.read_csv(V4, usecols=cols)
    if "sequence" in df.columns:
        raise RuntimeError("sequence column was loaded from the leaderboard")
    df["orth_min"] = df[["v4_ptx_min", "v4_btz_min"]].min(axis=1)
    df["cluster_id"] = df["cluster_id"].astype(int)
    return df


def load_manifest() -> pd.DataFrame:
    df = pd.read_csv(MANIFEST, sep="\t")
    if "sequence" in df.columns:
        raise RuntimeError("manifest unexpectedly contains a sequence column")
    df["cluster_id"] = df["cluster_id"].astype(int)
    df["length"] = df["length"].astype(int)
    df["family"] = df["route"].map(route_family)
    df["bin"] = df["length"].map(length_bin)
    df["unlocked"] = df["newly_unlocked"].astype(str).str.lower().eq("true")
    return df


def load_p1_esm(design_ids: set[str]) -> tuple[dict, int]:
    """Return {design_id: (mean, sample_std, n)} for designs with ≥2 P1 seeds."""
    series = []
    n_files = 0
    for seed in range(5):
        path = ROOT / "runs" / "portfolio_nov30" / f"p1_esm_s{seed}" / "esmfold2_summary.csv"
        if not path.exists():
            continue
        n_files += 1
        frame = pd.read_csv(path, usecols=["design_id", "esmfold2_ipsae_max"])
        frame = frame[frame["design_id"].isin(design_ids)]
        series.append(frame.set_index("design_id")["esmfold2_ipsae_max"].astype(float))
    if not series:
        return {}, 0
    mat = pd.concat(series, axis=1)
    out = {}
    for design_id, row in mat.iterrows():
        vals = pd.to_numeric(row, errors="coerce").dropna()
        if len(vals) >= 2:
            out[str(design_id)] = (float(vals.mean()), float(vals.std(ddof=1)), int(len(vals)))
    return out, n_files


def find_openmm() -> list[str]:
    root = ROOT / "runs" / "portfolio_nov30"
    hits = []
    if not root.exists():
        return hits
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        if path.suffix.lower() not in {".csv", ".tsv", ".json"}:
            continue
        if "openmm" in name or "md_summary" in name:
            hits.append(str(path.relative_to(ROOT)))
        if len(hits) >= 8:
            break
    return hits


def load_af2ig() -> pd.DataFrame | None:
    if not AF2IG.exists():
        return None
    frame = pd.read_csv(AF2IG)
    if "sequence" in frame.columns:
        frame = frame.drop(columns=["sequence"])
    return frame


def _as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1"])


def load_funnel() -> pd.DataFrame:
    df = pd.read_csv(FUNNEL, sep="\t")
    if "sequence" in df.columns:
        raise RuntimeError("funnel report unexpectedly contains a sequence column")
    if len(df) != 53:
        raise RuntimeError(f"expected 53 funnel rows, found {len(df)}")
    if int(df["esm_n_seeds"].min()) != 5 or int(df["ptx_n"].min()) != 3:
        raise RuntimeError("funnel is missing 5-seed ESMFold2 or 3-seed orthogonal scores")
    if int(df["btz_n"].min()) != 3 or int(df["chai_n"].min()) != 3:
        raise RuntimeError("funnel is missing 3-seed Boltz-2 or Chai-1 scores")
    df = df.copy()
    df["family"] = [portfolio_family(r, o) for r, o in zip(df["route"], df["origin_family"])]
    df["bin"] = df["length"].astype(int).map(length_bin)
    df["orth_min"] = df[["ptx_min_med", "btz_min_med"]].min(axis=1)
    df["selected"] = df["decision"].astype(str).str.startswith("selected")
    df["cluster_raw"] = df["cluster_raw"].astype(int)
    if set(df["family"]) - set(ROUTE_ORDER):
        raise RuntimeError(f"unmapped generator families: {set(df['family']) - set(ROUTE_ORDER)}")
    if int(df["selected"].sum()) != 20:
        raise RuntimeError(f"expected 20 portfolio seats, found {int(df['selected'].sum())}")
    if int(_as_bool(df["pass_official_70"]).sum()) != 53:
        raise RuntimeError("novelty pass is not 53/53 on the funnel")
    if int(_as_bool(df["pass_pxd_af2ig_5gates"]).sum()) != 50:
        raise RuntimeError("True AF2-IG pass count is not 50/53")
    return df


def load_true_af2ig(funnel: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(AF2IG_TRUE)
    if "sequence" in frame.columns:
        frame = frame.drop(columns=["sequence"])
    if len(frame) != 53:
        raise RuntimeError(f"expected 53 True AF2-IG rows, found {len(frame)}")
    merged = frame.merge(
        funnel[["design_id", "cluster_raw"]],
        on="design_id",
        how="left",
        validate="one_to_one",
    )
    if merged["cluster_raw"].isna().any():
        raise RuntimeError("True AF2-IG rows are missing cluster ids")
    merged["pass5"] = _as_bool(merged["pass_pxd_af2ig_5gates"])
    if int(merged["pass5"].sum()) != 50:
        raise RuntimeError("True AF2-IG summary is not 50/53")
    return merged


def load_gate_cascade() -> dict:
    cols = [
        "pass_length_40_100",
        "pass_0cys",
        "valid_aa",
        "chem_hotspot_count",
        "n_glycan_clashes_8A",
        "n_il7_epitope_contacts",
        "v4_ptx_min",
        "v4_btz_min",
        "v4_chai1_iptm_final",
        "cluster_id",
        "pass_strict_clean_4m",
    ]
    v4 = pd.read_csv(V4, usecols=cols)
    if "sequence" in v4.columns:
        raise RuntimeError("sequence column was loaded from the leaderboard")
    if len(v4) != 528:
        raise RuntimeError(f"expected 528 leaderboard rows, found {len(v4)}")
    chem = (
        _as_bool(v4["pass_length_40_100"])
        & _as_bool(v4["pass_0cys"])
        & _as_bool(v4["valid_aa"])
        & (pd.to_numeric(v4["chem_hotspot_count"], errors="coerce").fillna(1).eq(0))
    )
    gly_epi = (
        chem
        & pd.to_numeric(v4["n_glycan_clashes_8A"], errors="coerce").fillna(1).eq(0)
        & pd.to_numeric(v4["n_il7_epitope_contacts"], errors="coerce").fillna(0).ge(8)
    )
    consensus = (
        gly_epi
        & v4["v4_ptx_min"].astype(float).ge(0.75)
        & v4["v4_btz_min"].astype(float).ge(0.75)
        & v4["v4_chai1_iptm_final"].astype(float).ge(0.60)
    )
    n_consensus = int(consensus.sum())
    n_clusters = int(v4.loc[consensus, "cluster_id"].nunique())
    n_strict = int(_as_bool(v4["pass_strict_clean_4m"]).sum())
    if n_consensus != 84 or n_clusters != 51 or n_strict != 84:
        raise RuntimeError(
            f"4-model consensus changed: models={n_consensus}, clusters={n_clusters}, strict={n_strict}"
        )
    return {
        "master": 528,
        "chemistry": int(chem.sum()),
        "glycan_epitope": int(gly_epi.sum()),
        "consensus": n_consensus,
        "clusters": n_clusters,
    }


# ---------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------

def fig1(funnel: pd.DataFrame, af2: pd.DataFrame) -> dict:
    df = funnel.copy()
    fig = plt.figure(figsize=(11.8, 7.9))
    outer = fig.add_gridspec(
        2, 2,
        width_ratios=[1.14, 1.0],
        height_ratios=[1.02, 0.98],
        wspace=0.44,
        hspace=0.44,
        left=0.070,
        right=0.968,
        bottom=0.088,
        top=0.915,
    )
    gs_a = outer[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.044], wspace=0.055)
    ax = fig.add_subplot(gs_a[0, 0])
    cax = fig.add_subplot(gs_a[0, 1])
    axb = fig.add_subplot(outer[0, 1])
    gs_c = outer[1, :].subgridspec(1, 2, width_ratios=[1.0, 0.024], wspace=0.032)
    axc = fig.add_subplot(gs_c[0, 0])
    caxc = fig.add_subplot(gs_c[0, 1])

    # Panel A — Four-predictor consensus
    despine(ax, grid=True)
    ax.add_patch(Rectangle((0.75, 0.75), 0.20, 0.14, facecolor="#F3F8FE", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.80, 0.80), 0.15, 0.09, facecolor="#E6F0FA", edgecolor="none", zorder=0))

    norm = Normalize(vmin=0.28, vmax=0.82)
    cmap = CMAP_SCORE
    marks = df["cluster_raw"].isin(LANDMARKS)
    ax.scatter(
        df.loc[~marks, "esm_mean"],
        df.loc[~marks, "orth_min"],
        c=df.loc[~marks, "chai_med"],
        cmap=cmap,
        norm=norm,
        s=46,
        alpha=0.92,
        edgecolors="white",
        linewidths=0.55,
        zorder=3,
    )
    body = df.loc[marks & df["cluster_raw"].ne(1)]
    ax.scatter(
        body["esm_mean"],
        body["orth_min"],
        c=body["chai_med"],
        cmap=cmap,
        norm=norm,
        s=68,
        edgecolors=F4P["ink"],
        linewidths=0.95,
        zorder=4,
    )
    c1 = df.loc[df["cluster_raw"].eq(1)].iloc[0]
    ax.scatter(
        [float(c1.esm_mean)],
        [float(c1.orth_min)],
        s=290,
        marker="*",
        facecolors="none",
        edgecolors="#E69F00",
        linewidths=2.0,
        zorder=5,
    )
    ax.scatter(
        [float(c1.esm_mean)],
        [float(c1.orth_min)],
        c=[float(c1.chai_med)],
        cmap=cmap,
        norm=norm,
        s=215,
        marker="*",
        edgecolors=F4P["ink"],
        linewidths=0.85,
        zorder=6,
    )
    for val, dash in ((0.75, (0, (3.2, 1.6))), (0.80, (0, (1.2, 1.3)))):
        ax.axvline(val, color="#64748B", lw=0.95, ls=dash, zorder=1)
        ax.axhline(val, color="#64748B", lw=0.95, ls=dash, zorder=1)
    ax.text(0.623, 0.7525, "0.75 gate", fontsize=8.8, color="#475569", ha="left", va="bottom", zorder=2)
    ax.text(0.706, 0.8025, "0.80 tier", fontsize=8.8, color="#475569", ha="left", va="bottom", zorder=2)
    ax.text(0.75, 0.873, "0.75", fontsize=8.8, color="#475569", ha="center", va="top", zorder=2)
    ax.text(0.80, 0.873, "0.80", fontsize=8.8, color="#475569", ha="center", va="top", zorder=2)
    _add_3d_card(ax, V2_ASSETS / "cpx_C1.png", (0.018, 0.565, 0.255, 0.410), "Lead C1 pose", "#0F4D92")

    offsets = {
        1: (-18, 10, "right", "bottom"),
        6: (14, 9, "left", "bottom"),
        42: (16, -2, "left", "center"),
        16: (14, -14, "left", "top"),
        2: (18, 15, "left", "bottom"),
        47: (-4, 24, "center", "bottom"),
        26: (-22, 16, "right", "bottom"),
    }
    for cid, (dx, dy, ha, va) in offsets.items():
        row = df.loc[df["cluster_raw"].eq(cid)].iloc[0]
        lbl = "Lead C1" if cid == 1 else f"C{cid}"
        ax.annotate(
            lbl,
            xy=(float(row.esm_mean), float(row.orth_min)),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=9.2,
            fontweight="bold",
            color="#0F4D92" if cid == 1 else F4P["ink"],
            arrowprops={"arrowstyle": "-", "lw": 0.8, "color": "#64748B", "shrinkA": 1, "shrinkB": 3},
            zorder=6,
        )

    ax.set_xlim(0.618, 0.932)
    ax.set_ylim(0.732, 0.878)
    ax.set_xlabel("ESMFold2 ipSAE (5-seed mean)")
    ax.set_ylabel("min(Protenix, Boltz-2) ipSAE")
    panel_label(ax, "A", "Four-predictor consensus", x_let=-0.125, x_tit=-0.030, y=1.065)

    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cax.grid(False)
    cbar.outline.set_linewidth(0.8)
    cbar.outline.set_edgecolor("#94A3B8")
    cbar.ax.tick_params(length=2.8, width=0.9, labelsize=8.8, colors=F4P["ink"])
    cbar.set_label("Chai-1 ipTM", fontsize=10.4)

    # Panel B — Generative origin & chain length
    despine(axb, grid=True)
    axb.yaxis.grid(False)
    counts = {(fam, bin_name): 0 for fam in ROUTE_ORDER for bin_name in LENGTH_BINS}
    for row in df.itertuples(index=False):
        counts[(row.family, row.bin)] += 1
    y = np.arange(len(ROUTE_ORDER), dtype=float)
    axb.barh(y, np.full(len(ROUTE_ORDER), 35.0), height=0.58, color="#F8FAFC", edgecolor="none", zorder=1)
    left = np.zeros(len(ROUTE_ORDER))
    for bin_name in LENGTH_BINS:
        heights = np.array([counts[(fam, bin_name)] for fam in ROUTE_ORDER], dtype=float)
        axb.barh(
            y,
            heights,
            left=left,
            height=0.58,
            color=LENGTH_COLOR[bin_name],
            edgecolor="white",
            linewidth=0.75,
            label=bin_name,
            zorder=2,
        )
        left += heights
    n_tot = float(left.sum())
    for i, total in enumerate(left):
        pct = int(round(100.0 * total / n_tot))
        txt = f"{int(total)} ({pct}%)" if total >= 4 else f"{int(total)}"
        axb.text(total + 0.75, i, txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color=F4P["ink"])
    route_display = ["Surface redesign" if r == "Directed Evo" else r for r in ROUTE_ORDER]
    axb.set_yticks(y)
    axb.set_yticklabels(route_display, fontsize=9.6, fontweight="bold")
    axb.invert_yaxis()
    axb.set_xlabel("Non-redundant cluster representatives (n = 53)")
    axb.set_xlim(0, 45)
    axb.set_ylim(len(ROUTE_ORDER) - 0.48, -0.52)
    panel_label(axb, "B", "Generative origin & chain length", x_let=-0.16, x_tit=-0.06, y=1.065)
    _add_3d_card(axb, THUMBS_DIR / "C42.png", (0.405, 0.365, 0.185, 0.415), "PXDesign", "#009E73")
    _add_3d_card(axb, THUMBS_DIR / "C1.png",  (0.602, 0.365, 0.185, 0.415), "Boltz-2",  "#0F4D92")
    _add_3d_card(axb, THUMBS_DIR / "C26.png", (0.799, 0.365, 0.185, 0.415), "BindCraft", "#7E579A")
    axb.legend(
        loc="lower right",
        frameon=False,
        ncol=2,
        fontsize=8.8,
        title_fontsize=9.2,
        handlelength=1.15,
        columnspacing=0.85,
        borderaxespad=0.2,
        title="Chain length (aa)",
    )

    # Panel C — AlphaFold2 self-consistency
    despine(axc, grid=True)
    norm_r = Normalize(
        vmin=float(af2["true_ig_binder_rmsd_A"].min()),
        vmax=float(af2["true_ig_binder_rmsd_A"].max()),
    )
    cmap_r = CMAP_RMSD
    axc.add_patch(Rectangle((4.40, 0.90), 7.00 - 4.40, 0.068, facecolor="#F0FDF4", edgecolor="none", zorder=0))
    axc.axhline(0.90, color="#009E73", lw=1.1, ls=(0, (3.4, 1.8)), zorder=1)
    axc.axvline(7.00, color="#009E73", lw=1.1, ls=(0, (3.4, 1.8)), zorder=1)

    passed = af2["pass5"].to_numpy()
    axc.scatter(
        af2.loc[passed, "true_ig_ipae_A_mean"],
        af2.loc[passed, "true_ig_binder_plddt_mean"],
        c=af2.loc[passed, "true_ig_binder_rmsd_A"],
        cmap=cmap_r,
        norm=norm_r,
        s=58,
        marker="o",
        edgecolors=F4P["ink"],
        linewidths=0.45,
        alpha=0.93,
        zorder=3,
    )
    axc.scatter(
        af2.loc[~passed, "true_ig_ipae_A_mean"],
        af2.loc[~passed, "true_ig_binder_plddt_mean"],
        c=af2.loc[~passed, "true_ig_binder_rmsd_A"],
        cmap=cmap_r,
        norm=norm_r,
        s=76,
        marker="X",
        edgecolors=F4P["ink"],
        linewidths=0.75,
        zorder=4,
    )
    c1a = af2.loc[af2["cluster_raw"].eq(1)].iloc[0]
    axc.scatter(
        [float(c1a.true_ig_ipae_A_mean)],
        [float(c1a.true_ig_binder_plddt_mean)],
        s=295,
        marker="*",
        facecolors="none",
        edgecolors="#E69F00",
        linewidths=2.0,
        zorder=5,
    )
    axc.scatter(
        [float(c1a.true_ig_ipae_A_mean)],
        [float(c1a.true_ig_binder_plddt_mean)],
        s=215,
        marker="*",
        c=[float(c1a.true_ig_binder_rmsd_A)],
        cmap=cmap_r,
        norm=norm_r,
        edgecolors=F4P["ink"],
        linewidths=0.8,
        zorder=6,
    )
    call_c = {
        1: ("Lead C1 (4.84 Å)", (10, 6), "#0F4D92"),
        2: ("C2 (pLDDT 0.884)", (10, -4), F4P["ink"]),
        44: ("C44 (pLDDT 0.870)", (10, -3), F4P["ink"]),
        187: ("C187 (complex > 2.5 Å)", (-12, 10), F4P["ink"]),
    }
    for cid, (lbl, (dx, dy), col) in call_c.items():
        row = af2.loc[af2["cluster_raw"].eq(cid)].iloc[0]
        axc.annotate(
            lbl,
            xy=(float(row.true_ig_ipae_A_mean), float(row.true_ig_binder_plddt_mean)),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.1,
            fontweight="bold",
            ha="right" if dx < 0 else "left",
            va="center",
            color=col,
            zorder=6,
        )
    axc.text(
        6.92, 0.957, "50 / 53 (94.3%) pass all 5 criteria",
        fontsize=10.0, fontweight="bold", color="#065F46", ha="right", va="center",
    )
    axc.text(
        6.92, 0.945, "ipAE < 7.0 Å · pLDDT > 0.90 · fold < 1.5 Å · complex < 2.5 Å",
        fontsize=8.8, color="#047857", ha="right", va="center",
    )
    axc.text(7.02, 0.866, "7.0 Å gate", fontsize=8.7, color="#047857", ha="left", va="bottom", rotation=90)
    axc.set_xlim(4.42, 7.28)
    axc.set_ylim(0.860, 0.966)
    axc.set_xlabel("Target-templated AlphaFold2 ipAE (Å)")
    axc.set_ylabel("Binder pLDDT")
    panel_label(axc, "C", "Target-templated AlphaFold2 self-consistency (AF2-initial-guess)", x_let=-0.056, x_tit=-0.012, y=1.065)
    axc.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#334155", markeredgewidth=1.25, markersize=6.8, label="Pass 5 criteria (50)"),
            Line2D([0], [0], marker="X", color="none", markerfacecolor="#64748B", markeredgecolor=F4P["ink"], markeredgewidth=0.75, markersize=7.2, label="Fail criteria (3)"),
            Line2D([0], [0], marker="*", color="none", markerfacecolor="#0F4D92", markeredgecolor="#E69F00", markeredgewidth=0.9, markersize=10.5, label="Lead C1"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=9.0,
        borderaxespad=0.25,
        handletextpad=0.38,
        labelspacing=0.28,
    )
    cbar_r = fig.colorbar(plt.cm.ScalarMappable(norm=norm_r, cmap=cmap_r), cax=caxc)
    caxc.grid(False)
    cbar_r.outline.set_linewidth(0.8)
    cbar_r.outline.set_edgecolor("#94A3B8")
    cbar_r.ax.tick_params(length=2.8, width=0.9, labelsize=8.8, colors=F4P["ink"])
    cbar_r.set_label("Binder fold Cα RMSD (Å)", fontsize=10.4)

    assert_figure_clean(fig, "fig1")
    written = save_fig(fig, "supp_fig2_four_model_landscape")
    family_counts = {fam: int((df["family"] == fam).sum()) for fam in ROUTE_ORDER}
    if sum(family_counts.values()) != 53:
        raise RuntimeError(f"family counts do not sum to 53: {family_counts}")
    return {
        "n_designs": 53,
        "n_clusters_in_pool": int(df["cluster_raw"].nunique()),
        "n_selected": int(df["selected"].sum()),
        "af2_pass": int(af2["pass5"].sum()),
        "c1_esm_mean": round(float(c1.esm_mean), 4),
        "c1_orth_min": round(float(c1.orth_min), 4),
        "c1_chai": round(float(c1.chai_med), 4),
        "family_counts": family_counts,
        "files": written,
    }

# ---------------------------------------------------------------------------
# Figure 2 — cluster 88 lineage
# ---------------------------------------------------------------------------

def _parent_of_cluster(path: Path, cluster: str = "88") -> str | None:
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if str(row.get("cluster_id")) == cluster:
                return row["design_id"]
    return None


def _esm_row(design_id: str) -> dict:
    tags = [""] + [f"r{i}" for i in range(2, 21)]
    for tag in tags:
        path = ROOT / "runs" / f"esmfold2_surface26{tag}" / "esmfold2_summary.csv"
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["design_id"] == design_id:
                    b2t = float(row["esmfold2_ipsae_b2t"])
                    t2b = float(row["esmfold2_ipsae_t2b"])
                    return {
                        "max": float(row["esmfold2_ipsae_max"]),
                        "min": min(b2t, t2b),
                        "path": path,
                    }
    raise KeyError(design_id)


def _metric_from_globs(design_id: str, patterns: list[str], fields: list[str]) -> dict | None:
    root = ROOT / "runs"
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("design_id") == design_id:
                        return {key: row.get(key, "") for key in fields}
    return None


def _net_sub(path_a: Path, id_a: str, path_b: Path, id_b: str) -> int:
    seq_a = seq_b = None
    for path, design_id, slot in ((path_a, id_a, "a"), (path_b, id_b, "b")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["design_id"] == design_id:
                    if slot == "a":
                        seq_a = row["sequence"]
                    else:
                        seq_b = row["sequence"]
                    break
    if not seq_a or not seq_b:
        raise KeyError("lineage sequence missing")
    n = sum(aa != bb for aa, bb in zip(seq_a, seq_b)) + abs(len(seq_a) - len(seq_b))
    del seq_a, seq_b
    return int(n)


def _best_c088(tag: str) -> str | None:
    path = ROOT / "runs" / f"esmfold2_surface26{tag}" / "esmfold2_summary.csv"
    if not path.exists():
        return None
    best_id, best_score = None, -1.0
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if "088" not in row["design_id"]:
                continue
            score = float(row["esmfold2_ipsae_max"])
            if score > best_score:
                best_id, best_score = row["design_id"], score
    return best_id


def load_lineage() -> list[dict]:
    selected: dict[int, str] = {}
    for k in range(2, 21):
        path = ROOT / "runs" / f"directed_evo_surface26r{k}" / "parents.tsv"
        if not path.exists():
            continue
        parent = _parent_of_cluster(path)
        if parent:
            selected[k - 1] = parent
    if 1 not in selected:
        raise RuntimeError("cluster 88 mother was not found in the r2 parent table")

    nodes = []
    for round_id in sorted(selected):
        design_id = selected[round_id]
        esm = _esm_row(design_id)
        label = "母本" if round_id == 1 else f"r{round_id}"
        nodes.append(
            {
                "round": round_id,
                "label": label,
                "design_id": design_id,
                "role": "selected",
                "esm_max": esm["max"],
                "esm_min": esm["min"],
                "esm_path": esm["path"],
            }
        )

    # r12 was scored but not promoted: show the highest ESM child.
    r12 = _best_c088("r12")
    if r12 and all(node["design_id"] != r12 for node in nodes):
        esm = _esm_row(r12)
        nodes.append(
            {
                "round": 12,
                "label": "r12*",
                "design_id": r12,
                "role": "unpromoted_best",
                "esm_max": esm["max"],
                "esm_min": esm["min"],
                "esm_path": esm["path"],
            }
        )
    # r13 step3 is a single child of the r11 endpoint.
    r13 = _best_c088("r13")
    if r13 and all(node["design_id"] != r13 for node in nodes):
        esm = _esm_row(r13)
        nodes.append(
            {
                "round": 13,
                "label": "r13†",
                "design_id": r13,
                "role": "step3",
                "esm_max": esm["max"],
                "esm_min": esm["min"],
                "esm_path": esm["path"],
            }
        )

    mother = nodes[0]
    mother_path = mother["esm_path"]
    mother_id = mother["design_id"]
    orth_fields = ["protenix_ipsae_b2t", "protenix_ipsae_t2b", "boltz2_ipsae_b2t", "boltz2_ipsae_t2b"]
    for node in nodes:
        orth = _metric_from_globs(
            node["design_id"],
            ["orthogonal_surface26*/orthogonal_summary.csv", "orthogonal_surface26*/*/orthogonal_summary.csv"],
            orth_fields,
        )
        chai = _metric_from_globs(
            node["design_id"],
            ["chai1_gap_local/chai1_summary.csv", "chai1_surface26*/chai1_summary.csv", "chai1_surface26*/*/chai1_summary.csv"],
            ["chai1_iptm"],
        )
        if orth:
            node["ptx_min"] = min(float(orth["protenix_ipsae_b2t"]), float(orth["protenix_ipsae_t2b"]))
            node["btz_min"] = min(float(orth["boltz2_ipsae_b2t"]), float(orth["boltz2_ipsae_t2b"]))
        else:
            node["ptx_min"] = None
            node["btz_min"] = None
        node["chai"] = float(chai["chai1_iptm"]) if chai and str(chai["chai1_iptm"]).strip() else None
        node["net_sub"] = _net_sub(mother_path, mother_id, node["esm_path"], node["design_id"])
        node.pop("esm_path", None)
    return nodes


def fig2(nodes: list[dict]) -> dict:
    if (
        nodes[0]["design_id"] == "c088__mpnn_surf_3"
        and any(n["design_id"] == "r11c088__mpnn_surf_8" for n in nodes)
    ):
        ham = [n["net_sub"] for n in nodes if n["role"] == "selected"]
        if ham != [0, 7, 7, 7, 7, 9, 6, 6, 7, 9, 7]:
            raise RuntimeError(f"cluster 88 net substitutions changed: {ham}")

    labels = [n["label"] for n in nodes]
    x = np.arange(len(nodes))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.72, 4.35),
        gridspec_kw={"width_ratios": [1.45, 0.85], "wspace": 0.32},
        constrained_layout=True,
    )
    ax, axb = axes

    def series(key):
        return [np.nan if n[key] is None else n[key] for n in nodes]

    styles = [
        ("esm_max", "ESMFold2 max", OKABE["blue"], "o", "-"),
        ("esm_min", "ESMFold2 min", OKABE["sky"], "s", "--"),
        ("ptx_min", "Protenix min", OKABE["green"], "^", "-"),
        ("btz_min", "Boltz-2 min", OKABE["yellow"], "D", "-"),
        ("chai", "Chai-1 ipTM", OKABE["vermillion"], "X", "-"),
    ]
    for key, name, color, marker, ls in styles:
        ax.plot(x, series(key), color=color, marker=marker, ms=4.2, lw=1.15, ls=ls, label=name, zorder=3)

    # Shade the two rounds that did not beat the r11 ESM ceiling.
    if any(n["round"] == 12 for n in nodes):
        ax.axvspan(10.5, len(nodes) - 0.45, color=OKABE["vermillion"], alpha=0.08, zorder=0)
        ax.text(11.5, 0.62, "未超过 r11", ha="center", va="center", fontsize=6.2, color=OKABE["vermillion"])
    ax.axhline(0.75, color="#555555", lw=0.6, ls=(0, (1, 1.2)), zorder=1)
    ax.text(len(nodes) - 1.02, 0.758, "0.75", ha="right", va="bottom", fontsize=6, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylim(0.35, 0.96)
    ax.set_xlim(-0.4, len(nodes) - 0.55)
    ax.set_ylabel("界面分")
    ax.set_title("簇 88 被选谱系", loc="left", pad=34)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=6,
        columnspacing=0.8,
        handlelength=1.8,
        borderaxespad=0.0,
        frameon=False,
    )
    despine(ax)

    ham = [n["net_sub"] for n in nodes]
    colors = []
    for n in nodes:
        if n["role"] == "selected" and n["round"] == 11:
            colors.append(OKABE["vermillion"])
        elif n["role"] != "selected":
            colors.append(OKABE["yellow"])
        else:
            colors.append(OKABE["blue"])
    axb.bar(x, ham, color=colors, edgecolor="#1A1A1A", linewidth=0.35, width=0.72, zorder=2)
    for i, value in enumerate(ham):
        axb.text(i, value + 0.25, str(value), ha="center", va="bottom", fontsize=6)
    axb.set_xticks(x)
    axb.set_xticklabels(labels, rotation=40, ha="right")
    axb.set_ylim(0, 12)
    axb.set_ylabel("相对母本的净替换数")
    axb.set_title("净改，不累加来回突变", loc="left", pad=4)
    axb.yaxis.grid(True, lw=0.35, color="#E6E6E6", zorder=0)
    axb.set_axisbelow(True)
    despine(axb)
    axb.legend(
        handles=[
            Patch(facecolor=OKABE["blue"], edgecolor="#1A1A1A", label="被选子代"),
            Patch(facecolor=OKABE["vermillion"], edgecolor="#1A1A1A", label="r11 终点"),
            Patch(facecolor=OKABE["yellow"], edgecolor="#1A1A1A", label="r12* / r13†"),
        ],
        loc="upper left",
        fontsize=6,
    )

    end = next(n for n in nodes if n["design_id"] == "r11c088__mpnn_surf_8")
    fig.suptitle("定向进化触顶：ESM 上升，Protenix 持平，Boltz-2 与 Chai-1 走低", fontsize=10, x=0.01, ha="left")
    fig.text(
        0.01,
        -0.02,
        "母本是表面第 1 轮被选的 c088。r12* 为该轮 ESM 最高且未晋升；r13† 为 step3。"
        f"终点 ESM max {end['esm_max']:.4f}，Chai-1 {end['chai']:.3f}，净替换 {end['net_sub']}/68。"
        "来源：esmfold2_surface26*，orthogonal_surface26*，chai1_gap_local，chai1_surface26*。",
        fontsize=6.0,
        color="#333333",
        ha="left",
        va="top",
    )
    public = []
    for n in nodes:
        public.append({k: n[k] for k in ("label", "role", "esm_max", "esm_min", "ptx_min", "btz_min", "chai", "net_sub")})
    return {"nodes": public, "files": save_fig(fig, "fig2_directed_evo_divergence")}


# ---------------------------------------------------------------------------
# Figure 3 — receptor plasticity
# ---------------------------------------------------------------------------

def load_ca(path: Path, chain: str, offset: int) -> dict[int, np.ndarray]:
    ca: dict[int, np.ndarray] = {}
    with path.open() as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain:
                continue
            if line[12:16].strip() != "CA":
                continue
            if line[16] not in (" ", "A"):
                continue
            if line[26] not in (" ", ""):
                continue
            if line[17:20].strip() not in AA3:
                continue
            resi = int(line[22:26]) + offset
            if resi in ca and line[16] == "A":
                continue
            ca[resi] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
    return ca


def kabsch(p_xyz: np.ndarray, q_xyz: np.ndarray):
    c_p = p_xyz.mean(axis=0)
    c_q = q_xyz.mean(axis=0)
    cov = (p_xyz - c_p).T @ (q_xyz - c_q)
    u_mat, _, vt = np.linalg.svd(cov)
    det = float(np.sign(np.linalg.det(vt.T @ u_mat.T)))
    if det == 0.0:
        det = 1.0
    rot = vt.T @ np.diag([1.0, 1.0, det]) @ u_mat.T
    return rot, c_p, c_q


def apply_rt(xyz: np.ndarray, rot, c_p, c_q) -> np.ndarray:
    return (xyz - c_p) @ rot.T + c_q


def fit_devs(ref: dict, mob: dict, keys: list[int]) -> tuple[float, dict[int, float]]:
    p_xyz = np.stack([ref[k] for k in keys])
    q_xyz = np.stack([mob[k] for k in keys])
    rot, c_p, c_q = kabsch(p_xyz, q_xyz)
    moved = apply_rt(p_xyz, rot, c_p, c_q)
    dist = np.linalg.norm(moved - q_xyz, axis=1)
    rms = float(np.sqrt(np.mean(dist ** 2)))
    return rms, {k: float(d) for k, d in zip(keys, dist)}


def receptor_landscape() -> tuple[pd.DataFrame, dict[str, dict[int, float]]]:
    cas = {}
    for name, fname, chain, offset in CONFORMERS:
        cas[name] = load_ca(PDB_DIR / fname, chain, offset)
    ref = cas["3DI3_B_WT_I66"]
    rows = []
    curves = {}
    for name, _fname, _chain, _offset in CONFORMERS:
        mob = cas[name]
        core = [i for i in range(FULL_LO, FULL_HI + 1) if i in ref and i in mob]
        epi = [i for i in EPI if i in ref and i in mob]
        core_rms, core_dev = fit_devs(ref, mob, core)
        epi_rms, _epi_dev = fit_devs(ref, mob, epi) if len(epi) >= 3 else (float("nan"), {})
        rows.append(
            {
                "conformer": name,
                "core193": core_rms,
                "n_core": len(core),
                "epi16": epi_rms,
                "n_epi": len(epi),
                "V58": core_dev.get(58, np.nan),
                "L80": core_dev.get(80, np.nan),
                "Y139": core_dev.get(139, np.nan),
            }
        )
        curves[name] = core_dev
    frame = pd.DataFrame(rows)
    y139 = float(frame.loc[frame["conformer"] == "3UP1_B", "Y139"].iloc[0])
    if not (4.50 <= y139 <= 4.60):
        raise RuntimeError(f"3UP1_B Tyr139 core-frame shift {y139:.3f} is outside 4.50–4.60 Å")
    return frame, curves


def fig3(landscape: pd.DataFrame, curves: dict[str, dict[int, float]]) -> dict:
    show = landscape[landscape["conformer"] != "3DI3_B_WT_I66"].reset_index(drop=True)
    fig = plt.figure(figsize=(15.0, 5.2))
    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[1.25, 0.94, 0.98],
        wspace=0.27,
        left=0.050,
        right=0.986,
        bottom=0.145,
        top=0.845,
    )
    ax = fig.add_subplot(gs[0, 0])
    axm = fig.add_subplot(gs[0, 1])
    axb = fig.add_subplot(gs[0, 2])

    # Panel A — Per-residue backbone Cα shift with sleek domain architecture track
    despine(ax, grid=True)
    # Subtle hinge boundary line
    ax.axvline(109.5, color="#CBD5E1", lw=1.0, ls=(0, (3.0, 2.0)), zorder=1)
    # Top domain architecture bars (instead of heavy full-height background blocks)
    ax.add_patch(Rectangle((D1_LO, 8.70), D1_HI - D1_LO, 0.68, facecolor="#E6F0FA", edgecolor="#0F4D92", linewidth=0.9, zorder=5))
    ax.add_patch(Rectangle((D2_LO, 8.70), D2_HI - D2_LO, 0.68, facecolor="#FEF3C7", edgecolor="#B45309", linewidth=0.9, zorder=5))
    ax.text(0.5 * (D1_LO + D1_HI), 9.04, "D1 domain (17–109)", fontsize=9.2, fontweight="bold", ha="center", va="center", color="#0F4D92", zorder=6)
    ax.text(0.5 * (D2_LO + D2_HI), 9.04, "D2 domain (110–209)", fontsize=9.2, fontweight="bold", ha="center", va="center", color="#92400E", zorder=6)

    residues = np.arange(FULL_LO, FULL_HI + 1)
    heroes = {
        "3UP1_B": ("#D95F02", "3UP1 B (apo)", 2.15),
        "7OPB_A": ("#0F4D92", "7OPB A (binder)", 1.90),
        "6P67_G": ("#009E73", "6P67 G (mAb)", 1.90),
    }
    order = [name for name, *_rest in CONFORMERS if name != "3DI3_B_WT_I66"]
    hero_curves: dict[str, np.ndarray] = {}
    dim_stack = []
    for name in order:
        dev = curves[name]
        ys = np.array([dev.get(int(i), np.nan) for i in residues], dtype=float)
        if name in heroes:
            hero_curves[name] = ys
            continue
        dim_stack.append(ys)
        ax.plot(residues, ys, color="#94A3B8", alpha=0.45, lw=0.95, zorder=2)

    if dim_stack:
        arr_dim = np.vstack(dim_stack)
        with np.errstate(all="ignore"):
            ymin = np.nanmin(arr_dim, axis=0)
            ymax = np.nanmax(arr_dim, axis=0)
        valid = np.isfinite(ymin) & np.isfinite(ymax)
        ax.fill_between(residues[valid], ymin[valid], ymax[valid], color="#E2E8F0", alpha=0.65, zorder=1)

    for name, (color, _label, width) in heroes.items():
        ax.plot(residues, hero_curves[name], color=color, lw=width, solid_capstyle="round", zorder=4)

    guides = [
        (29, "N29", 26, 7.80, "center", "#8856A7", (0, (2.2, 1.6))),
        (45, "N45", 43, 8.22, "right", "#8856A7", (0, (2.2, 1.6))),
        (46, "Ile66", 48, 7.80, "left", F4P["ink"], (0, (1.2, 1.0))),
        (58, "Val58", 61, 8.22, "center", "#B64342", "-"),
        (80, "Leu80", 82, 7.80, "center", "#B64342", "-"),
        (131, "N131", 128, 7.80, "right", "#8856A7", (0, (2.2, 1.6))),
        (139, "Tyr139", 142, 8.22, "left", "#B64342", "-"),
        (162, "N162", 165, 7.80, "left", "#8856A7", (0, (2.2, 1.6))),
    ]
    for res, text, tx, ty, ha, color, ls in guides:
        y_lo = 0.0 if res in HOT else 7.22
        ax.plot([res, res], [y_lo, 7.62], color=color, lw=0.80 if res in HOT else 1.0, ls=ls, zorder=1, alpha=0.38 if res in HOT else 0.72)
        ax.scatter([res], [7.62], s=18, color=color, zorder=5)
        ax.text(tx, ty, text, ha=ha, va="bottom", fontsize=8.5, fontweight="bold", color=color, zorder=6)

    y139 = float(show.loc[show["conformer"].eq("3UP1_B"), "Y139"].iloc[0])
    if not (4.50 <= y139 <= 4.60):
        raise RuntimeError(f"Tyr139 annotation does not match the fit ({y139:.3f} Å)")

    # Short, clean non-crossing callouts near each conformer's peak
    peak_specs = [
        ("3UP1_B", 136, (108, 6.25), "right"),
        ("6P67_G", 94, (97, 4.55), "left"),
        ("7OPB_A", 152, (172, 3.35), "left"),
    ]
    for name, x_at, (tx, ty), ha in peak_specs:
        color, label, _w = heroes[name]
        y_at = float(hero_curves[name][int(np.where(residues == x_at)[0][0])])
        ax.annotate(
            label,
            xy=(x_at, y_at),
            xytext=(tx, ty),
            textcoords="data",
            color=color,
            fontsize=8.9,
            fontweight="bold",
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85, "shrinkA": 2, "shrinkB": 3},
            zorder=6,
        )

    dim_epi = show.loc[~show["conformer"].isin(heroes), "epi16"].astype(float)
    if len(dim_epi) != 5:
        raise RuntimeError(f"expected 5 dim conformers, found {len(dim_epi)}")
    dim_label = f"5 stable conformers ({float(dim_epi.min()):.2f}–{float(dim_epi.max()):.2f} Å)"
    ax.set_xlim(FULL_LO - 2, FULL_HI + 2)
    ax.set_ylim(0, 9.65)
    ax.set_xlabel("Residue position (3DI3 ectodomain numbering)")
    ax.set_ylabel("Backbone Cα deviation (Å)")
    ax.legend(
        handles=[
            Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", linewidth=0.8, label=dim_label),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        frameon=False,
        fontsize=8.6,
        borderaxespad=0.0,
        handlelength=1.3,
    )
    panel_label(ax, "A", "Per-residue backbone Cα shift", x_let=-0.095, x_tit=-0.015, y=1.065)

    # Panel B — 3D superposition of D1–D2 hinge & Tyr139 loop swing
    axm.set_xlim(0.0, 1.0)
    axm.set_ylim(0.0, 1.0)
    axm.axis("off")
    card_m = FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.96,
        boxstyle="round,pad=0.008,rounding_size=0.028",
        facecolor="white", edgecolor="#E2E8F0", linewidth=0.95, zorder=1,
    )
    axm.add_patch(card_m)
    if (V2_ASSETS / "s3_plasticity_zoom.png").exists():
        ins_m = axm.inset_axes([0.03, 0.14, 0.94, 0.74], zorder=2)
        ins_m.imshow(_crop_rgb(V2_ASSETS / "s3_plasticity_zoom.png", pad=6), interpolation="lanczos")
        ins_m.axis("off")
    fx_w = [pe.withStroke(linewidth=2.8, foreground="white")]
    t_y139 = axm.text(0.36, 0.915, "Tyr139 (4.55 Å swing)", fontsize=8.8, fontweight="bold", color="#D95F02", ha="center", va="center", zorder=6)
    t_y139.set_path_effects(fx_w)
    axm.plot([0.42, 0.52], [0.89, 0.80], color="#D95F02", lw=1.2, zorder=5)
    t_vl = axm.text(0.84, 0.925, "Val58 / Leu80", fontsize=8.6, fontweight="bold", color="#B64342", ha="center", va="center", zorder=6)
    t_vl.set_path_effects(fx_w)
    axm.plot([0.78, 0.72], [0.90, 0.83], color="#B64342", lw=1.1, zorder=5)
    axm.text(0.18, 0.125, "D2 domain", fontsize=8.6, fontweight="bold", color="#92400E", ha="center", va="bottom", zorder=6)
    axm.text(0.82, 0.125, "D1 domain", fontsize=8.6, fontweight="bold", color="#0F4D92", ha="center", va="bottom", zorder=6)
    axm.legend(
        handles=[
            Patch(facecolor="#5B7088", edgecolor="none", label="3DI3 (IL-7)"),
            Patch(facecolor="#D95F02", edgecolor="none", label="3UP1 B (apo)"),
            Patch(facecolor="#0F4D92", edgecolor="none", label="7OPB A (binder)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.50, 0.015),
        ncol=3,
        frameon=False,
        fontsize=7.9,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.70,
    )
    panel_label(axm, "B", "3D Tyr139 loop swing", x_let=-0.06, x_tit=0.03, y=1.065)

    # Panel C — Orthosteric epitope vs. global core RMSD
    despine(axb, grid=True)
    x_diag = np.linspace(0.24, 1.92, 50)
    axb.fill_between(x_diag, 0.06, x_diag, color="#F0F9FF", alpha=0.68, zorder=0)
    axb.plot([0.24, 1.84], [0.24, 1.84], color="#64748B", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    axb.text(1.30, 1.18, "y = x", fontsize=9.0, color="#64748B", ha="left", va="top", style="italic")
    axb.text(1.86, 0.14, "Epitope more rigid than global core", fontsize=8.4, color="#0F4D92", ha="right", va="bottom", style="italic")

    label_at = {
        "3DI2_B": (0.56, 0.34, "center", "3DI2 B/D (IL-7)"),
        "3DI2_D": None,
        "7OPB_A": (0.64, 0.90, "right", "7OPB A (binder)"),
        "5J11_B": (1.07, 0.62, "left", "5J11 B (TSLP)"),
        "6P67_G": (1.03, 0.93, "left", "6P67 G (mAb)"),
        "3UP1_A": (1.13, 0.36, "left", "3UP1 A (apo)"),
        "6P50_C": (1.44, 0.46, "center", "6P50 C (D1)"),
        "3UP1_B": (1.42, 1.66, "right", "3UP1 B (apo)"),
    }
    for _, row in show.iterrows():
        name = row["conformer"]
        px, py = float(row.core193), float(row.epi16)
        axb.scatter([px], [py], s=95, color="white", edgecolors="none", zorder=2)
        axb.scatter(
            [px], [py], s=72, color=CONF_COLOR[name],
            edgecolors=F4P["ink"], linewidths=0.75, zorder=3,
        )
        spec = label_at[name]
        if spec is None:
            continue
        tx, ty, ha, text = spec
        axb.annotate(
            text,
            xy=(px, py),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=8.9,
            fontweight="bold",
            ha=ha,
            va="center",
            color=F4P["ink"],
            arrowprops={"arrowstyle": "-", "lw": 0.8, "color": "#64748B", "shrinkA": 1, "shrinkB": 4},
            zorder=4,
        )
    axb.set_xlim(0.26, 1.92)
    axb.set_ylim(0.08, 1.84)
    axb.set_xlabel("Global D1–D2 core Cα RMSD (Å)")
    axb.set_ylabel("Orthosteric epitope Cα RMSD (Å)")
    panel_label(axb, "C", "Epitope vs. global core rigidity", x_let=-0.125, x_tit=-0.025, y=1.065)

    assert_figure_clean(fig, "fig3")
    payload = {
        "rows": [
            {
                k: (None if isinstance(v, float) and not np.isfinite(v) else (round(v, 3) if isinstance(v, float) else v))
                for k, v in rec.items()
            }
            for rec in show.to_dict(orient="records")
        ],
        "files": save_fig(fig, "supp_fig3_multipdb_receptor_plasticity"),
    }
    return payload

# ---------------------------------------------------------------------------
# Figure 4
# ---------------------------------------------------------------------------

def load_literature() -> pd.DataFrame:
    frame = pd.read_csv(LIT, usecols=["design_id", "esmfold2_ipsae_max", "length"])
    frame["source"] = frame["design_id"].map(literature_source)
    frame["ipsae"] = frame["esmfold2_ipsae_max"].astype(float)
    return frame


def load_gates() -> pd.DataFrame:
    frame = pd.read_csv(GATES, sep="\t")
    return frame


def _rate(frame: pd.DataFrame, column: str, predicate) -> tuple[int, int]:
    vals = []
    for raw in frame[column]:
        num = fnum(raw)
        if num is None:
            continue
        vals.append(predicate(num))
    return int(sum(vals)), int(len(vals))


def fig4(lit: pd.DataFrame, funnel: pd.DataFrame, cascade: dict) -> dict:
    order = ["AlphaProteo", "PXDesign", "Cao 2022", "RFdiffusion", "Top-20"]
    groups = {src: lit.loc[lit["source"] == src, "ipsae"].to_numpy(dtype=float) for src in order if src != "Top-20"}
    if any(len(groups[name]) == 0 for name in groups) or set(lit["source"]) - set(groups):
        raise RuntimeError(f"unexpected literature sources: {lit['source'].value_counts().to_dict()}")
    ours = funnel.loc[funnel["selected"], "esm_mean"].to_numpy(dtype=float)
    if len(ours) != 20:
        raise RuntimeError(f"expected 20 portfolio means, found {len(ours)}")
    groups["Top-20"] = ours
    c1 = float(funnel.loc[funnel["cluster_raw"].eq(1), "esm_mean"].iloc[0])
    if abs(c1 - 0.89844) > 5e-4:
        raise RuntimeError(f"C1 5-seed mean is {c1}, not 0.898")

    fig = plt.figure(figsize=(12.2, 5.0))
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.12, 1.0],
        wspace=0.52,
        left=0.060,
        right=0.985,
        bottom=0.165,
        top=0.845,
    )
    ax = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])

    # Panel A — Unified ESMFold2 benchmark
    despine(ax, grid=True)
    ax.xaxis.grid(False)
    positions = np.arange(len(order))
    ax.axvspan(positions[-1] - 0.44, positions[-1] + 0.44, color="#EFF6FF", zorder=0)

    rng = np.random.default_rng(27)
    for i, name in enumerate(order):
        vals = np.asarray(groups[name], dtype=float)
        is_ours = (name == "Top-20")
        v_face = "#3775BA" if is_ours else "#CBD5E1"
        v_edge = "#0F4D92" if is_ours else "#64748B"
        pt_col = "#0F4D92" if is_ours else "#475569"
        if len(vals) >= 8:
            body = ax.violinplot([vals], positions=[i], widths=0.68, showextrema=False, bw_method=0.35)
            for part in body["bodies"]:
                part.set_facecolor(v_face)
                part.set_edgecolor(v_edge)
                part.set_alpha(0.36 if is_ours else 0.45)
                part.set_linewidth(0.95)
            ax.boxplot(
                [vals],
                positions=[i],
                widths=0.20,
                showfliers=False,
                medianprops={"color": "#0F4D92" if is_ours else F4P["ink"], "lw": 1.6},
                boxprops={"color": v_edge, "lw": 1.05},
                whiskerprops={"color": v_edge, "lw": 0.95},
                capprops={"color": v_edge, "lw": 0.95},
                zorder=3,
            )
        else:
            med = float(np.median(vals))
            ax.plot([i - 0.18, i + 0.18], [med, med], color=F4P["ink"], lw=1.7, zorder=4, solid_capstyle="round")
        jitter = rng.uniform(-0.075, 0.075, size=len(vals)) if len(vals) > 1 else np.zeros(len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=36 if len(vals) < 8 else 28,
            c=pt_col,
            edgecolors="white",
            linewidths=0.45,
            alpha=0.90,
            zorder=4,
        )

    ax.scatter(
        [positions[-1]], [c1], s=230, marker="*",
        facecolors="none", edgecolors="#E69F00", linewidths=1.9, zorder=5,
    )
    ax.scatter(
        [positions[-1]], [c1], s=165, marker="*",
        c="#0F4D92", edgecolors=F4P["ink"], linewidths=0.7, zorder=6,
    )
    ax.annotate(
        "Lead C1 (0.898)",
        xy=(positions[-1], c1),
        xytext=(-14, 9),
        textcoords="offset points",
        fontsize=9.3,
        fontweight="bold",
        ha="center",
        va="bottom",
        color="#0F4D92",
    )

    line_specs = (
        (0.8884, (0, (3.2, 1.6)), "AlphaProteo max  0.888", 1.85, "bottom"),
        (0.8434, (0, (2.2, 1.5)), "PXDesign  0.843", 2.05, "bottom"),
        (0.8299, (0, (1.2, 1.2)), "RFdiffusion max  0.830", 0.55, "top"),
    )
    for ypos, dash, lab, xpos, va in line_specs:
        ax.axhline(ypos, color="#94A3B8", lw=0.78, alpha=0.78, ls=dash, zorder=1)
        off_y = 0.004 if va == "bottom" else -0.005
        ax.text(
            xpos, ypos + off_y, lab,
            fontsize=8.2, fontweight="bold", color="#64748B", ha="center", va=va,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            zorder=2,
        )

    tick_labels = [
        f"AlphaProteo\n(n = {len(groups['AlphaProteo'])})",
        f"PXDesign\n(n = {len(groups['PXDesign'])})",
        f"Cao 2022\n(n = {len(groups['Cao 2022'])})",
        f"RFdiffusion\n(n = {len(groups['RFdiffusion'])})",
        "Selected 20\n(this study)",
    ]
    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, fontsize=9.0)
    ax.get_xticklabels()[-1].set_color("#0F4D92")
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylabel("ESMFold2 interface score (ipSAE)")
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylim(0.465, 1.115)
    ax.set_xlim(-0.55, len(order) - 0.42)
    _add_3d_card(ax, V2_ASSETS / "lit_alphaproteo.png", (0.015, 0.755, 0.185, 0.230), "AlphaProteo", "#475569")
    _add_3d_card(ax, V2_ASSETS / "lit_cao2022.png",     (0.408, 0.755, 0.185, 0.230), "Cao 2022",    "#475569")
    _add_3d_card(ax, V2_ASSETS / "lit_rfd.png",         (0.604, 0.755, 0.185, 0.230), "RFdiffusion", "#475569")
    _add_3d_card(ax, THUMBS_DIR / "C1.png",             (0.800, 0.755, 0.185, 0.230), "Lead C1",     "#0F4D92")
    panel_label(ax, "A", "Unified ESMFold2 benchmark", x_let=-0.105, x_tit=-0.020, y=1.065)

    # Panel B — Candidate filtering progression
    despine(axb, grid=True)
    axb.yaxis.grid(False)
    stages = [
        ("Evaluated 4-model pool", cascade["master"], f"{cascade['master']} designs"),
        ("Clean chemistry (0 Cys)", cascade["chemistry"], f"{cascade['chemistry']} / 528 (74.6%)"),
        ("N-glycan & epitope clear", cascade["glycan_epitope"], f"{cascade['glycan_epitope']} / 528 (≥ 8 Å)"),
        ("4-predictor consensus", cascade["consensus"], "84 → 51 clusters"),
        ("Public novelty ≤ 70%", 53, "53 / 53 novel"),
        ("AF2 self-consistency", 50, "50 / 53 pass (94.3%)"),
        ("Selected diverse panel", 20, "20 (< 50% seq ID)"),
    ]
    y = np.arange(len(stages))[::-1]
    values = [item[1] for item in stages]
    palette = ["#64748B", "#475569", "#3775BA", "#1E5AA8", "#009E73", "#0D9488", "#0F4D92"]
    axb.axhspan(-0.42, 0.42, color="#EFF6FF", zorder=0)
    axb.barh(y, values, color=palette, edgecolor="white", linewidth=0.6, height=0.58, zorder=2)
    for idx_s, ((_name, value, label), yi) in enumerate(zip(stages, y)):
        is_final = (idx_s == len(stages) - 1)
        axb.text(
            value + 11, yi, label,
            va="center", ha="left", fontsize=9.1, fontweight="bold",
            color="#0F4D92" if is_final else F4P["ink"],
        )
    axb.set_yticks(y)
    axb.set_yticklabels([item[0] for item in stages], fontsize=9.4, fontweight="bold")
    axb.get_yticklabels()[-1].set_color("#0F4D92")
    axb.set_xlabel("Candidate count")
    axb.set_xlim(0, 695)
    axb.set_ylim(-0.55, len(stages) - 0.45)
    _add_3d_card(axb, V2_ASSETS / "cpx_C1.png",  (0.440, 0.035, 0.175, 0.425), "Lead C1", "#0F4D92")
    _add_3d_card(axb, V2_ASSETS / "cpx_C42.png", (0.625, 0.035, 0.175, 0.425), "C42",     "#009E73")
    _add_3d_card(axb, V2_ASSETS / "cpx_C2.png",  (0.810, 0.035, 0.175, 0.425), "C2",      "#D97706")
    panel_label(axb, "B", "Candidate filtering progression", x_let=-0.16, x_tit=-0.05, y=1.065)

    assert_figure_clean(fig, "fig4")
    return {
        "literature_n": {k: int(len(v)) for k, v in groups.items()},
        "literature_median": {k: round(float(np.median(v)), 4) for k, v in groups.items()},
        "c1_esm_mean": round(c1, 4),
        "cascade": {
            "master": cascade["master"],
            "chemistry": cascade["chemistry"],
            "glycan_epitope": cascade["glycan_epitope"],
            "consensus_designs": cascade["consensus"],
            "consensus_clusters": cascade["clusters"],
            "novelty": "53/53",
            "af2ig": "50/53",
            "portfolio": 20,
        },
        "files": save_fig(fig, "supp_fig4_literature_gates_and_repro"),
    }

# ---------------------------------------------------------------------------
# Gallery
# ---------------------------------------------------------------------------

def _fmt_focus(focus: dict) -> str:
    bits = []
    for cid in ("211", "41", "74", "145", "24"):
        rec = focus[cid]
        state = "新解锁" if rec["newly_unlocked"] else "补缺前已解锁"
        bits.append(f"簇 {cid}（{state}，{rec['family']}，{rec['length']} aa，ipSAE {rec['ipsae']:.4f}）")
    return "；".join(bits)


def write_gallery(stats: dict) -> None:
    f1, f2, f3, f4 = stats["fig1"], stats["fig2"], stats["fig3"], stats["fig4"]
    end = next(n for n in f2["nodes"] if n["label"] == "r11")
    mother = f2["nodes"][0]
    r12 = next((n for n in f2["nodes"] if n["label"] == "r12*"), None)
    r13 = next((n for n in f2["nodes"] if n["label"] == "r13†"), None)
    y139 = next(r for r in f3["rows"] if r["conformer"] == "3UP1_B")
    fig5_png = OUT / "fig5_peak_valley_v2_wetlab.png"
    fig5_pdf = OUT / "fig5_peak_valley_v2_wetlab.pdf"
    if fig5_png.exists():
        fig5_block = (
            "![图5 峰谷与湿实验](figures/fig5_peak_valley_v2_wetlab.png)\n\n"
            "四格来自同一套零泄漏留一，逐项数字在 `docs/05_PEAK_VALLEY_RETHINK.md`。"
            "A 是 Claude-90（n=90）与 Blind-42 strong 对 none（n=27）上七类表示的嵌套 ROC-AUC。"
            "Blind-42 没有十模型均值，mean10 记为叉。"
            "B 是五个生成器内部重拟合的 min4 与序列 kNN，竖线是全体合并的同一分数。"
            "C 左是 Adaptyv 与 Twist 的 35 / 12 / 3 / 40，右是多数类 0.544、最佳硬调用 min4 0.700、供应商一致 0.833、对称潜状态上限 0.908。"
            "D 是 51 个洁净簇的共识区：峰 3、过渡 44、谷 4。黑边是其中的前 20。"
            "竖虚线是 Blind-42 合并分四分位 0.60 与 0.80，横点线是 Claude-90 的 0.40 与 0.70。\n\n"
            "PNG 与 PDF 由 `runs/portfolio_nov30/scripts/peak_valley_v2_study.py --redraw` 从已保存的表重画。画廊脚本不覆盖这两个文件。\n"
        )
    else:
        fig5_block = (
            "图 5（`docs/figures/fig5_peak_valley_v2_wetlab.png` 与同名 PDF）由峰谷专项分析脚本独立绘制峰谷与湿实验对照。"
            "本脚本不创建、不覆盖该文件。文件落地后重跑本脚本，画廊会自动把图嵌进来。\n"
        )
    p1 = (
        f"P1 ESM 目前在盘 {f1['p1_seeds_on_disk']}/5 个 seed，图 1 给 {f1['p1_errorbars']} 个洁净簇代表画了 ±1 样本标准差。"
        if f1["p1_seeds_on_disk"]
        else "P1 的 5 个 ESM seed 都还没有摘要，图 1 暂不画误差线。"
    )
    if f4["af2"]:
        af2_line = (
            f"AF2-IG 摘要已有 {f4['af2']['n']} 条。它和文献服务器不是同一口径，所以没有画进图 4 的柱子；"
            f"其中 ipAE < 7 为 {f4['af2']['ipae_lt7'][0]}/{f4['af2']['ipae_lt7'][1]}，"
            f"单体相对复合物 Cα RMSD ≤ 3 Å 为 {f4['af2']['mono_vs_cplx_le3'][0]}/{f4['af2']['mono_vs_cplx_le3'][1]}。"
        )
    else:
        af2_line = "AF2-IG 摘要还没有写入 `runs/portfolio_nov30/p1_af2ig/af2ig_summary.csv`。文件出现后重跑即可记入统计，仍然不会把 ipAE < 7 当成淘汰线。"
    if stats["openmm"]:
        md_line = "检测到 OpenMM 摘要：" + "、".join(f"`{p}`" for p in stats["openmm"]) + "。四张旗舰图不直接画轨迹；摘要路径记在 `figure_build_stats.json`。"
    else:
        md_line = "OpenMM MD 摘要尚未出现。完成后把 csv/tsv/json 放在 `runs/portfolio_nov30/` 且文件名含 `openmm` 或 `md_summary`，重跑会把它记入统计。"

    family = "、".join(f"{k} {v}" for k, v in f1["family_counts"].items() if v)
    text = f"""# 可视化画廊

本页是公开仓库的图解入口。五张主图放在 `docs/figures/`，PyMOL 结合画廊沿用 `figures/binding_gallery_v4/`。图中只有编号、分数和结构偏差，没有氨基酸序列。

重跑（只占 CPU）：

```bash
CUDA_VISIBLE_DEVICES="" /root/autodl-tmp/changjiang/envs/bindcraft/bin/python \\
  /root/autodl-tmp/changjiang/runs/portfolio_nov30/scripts/build_github_figures.py
```

脚本会重写图 1–4 和本页。`fig5_peak_valley_v2_wetlab` 不在此脚本的输出名单里。P1 的 5-seed ESM、AF2-IG 和 OpenMM 摘要一旦落盘，同一次命令会把它们收进图注和 `docs/figures/figure_build_stats.json`。

{p1}{af2_line}{md_line}

---

## 图 1　主榜全景与 51 个洁净簇

![图1 四模型全景与洁净簇解锁](figures/fig1_four_model_landscape.png)

左图是主榜全部 {f1['n_designs']} 条。横轴是官方单次 ESMFold2 ipSAE，纵轴是 Protenix min 与 Boltz-2 min 的较小值，颜色是 Chai-1 ipTM。三条竖线是同一流程复现的文献锚点：RFdiffusion 0.8299、PXDesign 0.8434、AlphaProteo 0.8884。横线 0.75 是正交模型的建池门槛。黑边圆点是 51 个洁净簇代表，星标是现役冠军 `mpnn_surf_6`（ipSAE {f1['champion_ipsae']:.4f}，正交 min {f1['champion_orth_min']:.4f}，Chai-1 {f1['champion_chai']:.4f}）。

重点簇按 manifest 的解锁标记书写，不把已经在榜的簇再叫成新解锁：{_fmt_focus(f1['focus'])}。

右图把这 51 个代表按生成路线和长度段堆叠。左柱、无斜线是补缺前已经解锁的 {f1['n_old']} 个簇；右柱、斜线是这次把 Protenix、Boltz-2 和 Chai-1 补齐之后新解锁的 {f1['n_new']} 个簇。路线计数：{family}。RFdiffusion3 只有 1 个簇，单独成柱，不并进 Directed Evo。

## 图 2　簇 88 的定向进化为什么停

![图2 定向进化触顶与模型分化](figures/fig2_directed_evo_divergence.png)

左图是簇 88 从母本走到 r11，再放到 r12 最高分和 r13 step3 上的四条轨迹。母本 ESM max {mother['esm_max']:.4f}，r11 终点 {end['esm_max']:.4f}。Protenix min 停在 0.79 附近。Boltz-2 min 在 r4 为 {next(n['btz_min'] for n in f2['nodes'] if n['label']=='r4'):.3f}，到 r11 降到 {end['btz_min']:.3f}。Chai-1 ipTM 从母本 {mother['chai']:.3f} 降到 r11 的 {end['chai']:.3f}。r3 的 Chai-1 和 r2、r3 的正交分现在都在摘要里，图上照实画出；早先的谱系草图曾把这几格记成缺分。

右图是相对母本的净替换，只算现在还不一样的位点，来回改掉的不累加。母本到 r11 的净替换是 0、7、7、7、7、9、6、6、7、9、7，终点 {end['net_sub']}/68。r12 最高 ESM {r12['esm_max']:.4f}，r13 step3 {r13['esm_max']:.4f}，都没有超过 r11。单模型继续爬山抬的是 ESM，正交模型不跟着走，所以这条线止损。

## 图 3　受体构象塑性

![图3 多 PDB 受体塑性](figures/fig3_multipdb_receptor_plasticity.png)

七个 PDB 给出九个实验构象：`3DI3_B_WT_I66`、`3DI2` 的 B/D、`3UP1` 的 A/B、`5J11` 的 B、`7OPB` 的 A、`6P50` 的 C、`6P67` 的 G。5J11 与 7OPB 的作者编号用 −20 对齐到 3DI3 的构造编号。

左图分组柱是相对 `3DI3_B_WT_I66` 的 Core193 RMSD、16 个 IL-7 表位残基 RMSD，以及 Val58、Leu80、Tyr139 在全核心叠合下的 Cα 偏移。3UP1 链 B 的 Tyr139 为 {y139['Y139']:.2f} Å，Val58 为 {y139['V58']:.2f} Å；其余构象的 Val58 多落在 1–2 Å，读作表位呼吸而不是整段表位被挪走。6P50 只有 D1，Tyr139 柱空着。

右图是同一套核心叠合下、构造编号 17–209 的逐残基 Cα 偏差。下方轨道标出 16 个表位位点、三个热点、B46（晶体里常为 Thr，设计文件改回 Ile66）和四个 N-糖基化位点 N29、N45、N131、N162。3UP1_B 用最粗的朱红色。

## 图 4　文献复现与骨架门

![图4 文献复现与门槛诊断](figures/fig4_literature_gates_and_repro.png)

左图用文献复现的 38 条已发表湿实验 binder，按来源与本项目 51 个簇代表放在同一把 ESMFold2 ipSAE 尺子上。RFdiffusion、PXDesign、AlphaProteo、Cao 2022 分开，因为 Cao 2022 不是 RFdiffusion。n≥8 才画小提琴，小样本只保留箱线和散点。三条参考线仍是 0.8299、0.8434、0.8884。星标是本项目冠军 0.9013。

右图只统计物理分前 100 里、带 PXDesign 自身骨架门的 20 条（`metric_scope=self`）。AF2 binder RMSD < 1 Å 为 20/20，Protenix binder pTM > 0.88 为 19/20，AF2 pLDDT > 0.9 为 8/20，AF2 ipAE < 7 只有 1/20。RMSD 和 binder pTM 几乎全过，ipAE < 7 会把同一批骨架切掉，所以不能拿 ipAE < 7 做一刀切。亲本继承的 30 条和没有这些列的 50 条不进分母。

## 图 5　峰谷与湿实验

{fig5_block}

## 结合画廊

既有 PyMOL 画廊在 `figures/binding_gallery_v4/`。八个复合物共用一台相机：受体灰，结合蛋白蓝，IL-7 表位橙色，糖基化位点紫色。冠军是 `mpnn_surf_6`。

![八联结合画廊](../figures/binding_gallery_v4/fig1_top8_unified_binding_gallery.png)

![表位叠合](../figures/binding_gallery_v4/fig2_superimposed_epitope_overview.png)

![冠军界面特写](../figures/binding_gallery_v4/fig3_champion_mpnn_surf_6_closeup.png)

| 面板 | 文件 | 简称 |
| --- | --- | --- |
| a | `panels/panel_01_mpnn_surf_6.png` | 现役冠军 mpnn_surf_6 |
| b | `panels/panel_02_ng_8.png` | ng_8 |
| c | `panels/panel_03_ng_14.png` | ng_14 |
| d | `panels/panel_04_L80_ssm_1.png` | L80_ssm_1 |
| e | `panels/panel_05_l87_combo_5.png` | l87_combo_5 |
| f | `panels/panel_06_L92_rank_4.png` | L92_rank_4 |
| g | `panels/panel_07_l75_mpnn1.png` | l75_mpnn1 |
| h | `panels/panel_08_L70_N41T.png` | L70_N41T |

糖基距离以画廊统计为准：冠军到 N29 的最近重原子约 8.9 Å，到 N45、N131、N162 更远，8 Å 糖冲突为 0。单张面板的 PDF 与 `top8_aligned_complexes.pse` 在同一目录。

## 文件

| 图 | PNG | PDF |
| --- | --- | --- |
| 1 | `docs/figures/fig1_four_model_landscape.png` | `docs/figures/fig1_four_model_landscape.pdf` |
| 2 | `docs/figures/fig2_directed_evo_divergence.png` | `docs/figures/fig2_directed_evo_divergence.pdf` |
| 3 | `docs/figures/fig3_multipdb_receptor_plasticity.png` | `docs/figures/fig3_multipdb_receptor_plasticity.pdf` |
| 4 | `docs/figures/fig4_literature_gates_and_repro.png` | `docs/figures/fig4_literature_gates_and_repro.pdf` |
| 5 | `docs/figures/fig5_peak_valley_v2_wetlab.png` | `docs/figures/fig5_peak_valley_v2_wetlab.pdf` |
"""
    if fig5_pdf.exists() or fig5_png.exists():
        text += "\n图 5 文件已在目录中，本次没有改动。\n"
    assert_no_leak(text, "gallery markdown")
    GALLERY.parent.mkdir(parents=True, exist_ok=True)
    GALLERY.write_text(text, encoding="utf-8")


def main() -> None:
    configure_style()
    funnel = load_funnel()
    af2 = load_true_af2ig(funnel)
    cascade = load_gate_cascade()
    stats = {}
    if STATS_PATH.exists():
        try:
            stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            stats = {}
    stats["fig1"] = fig1(funnel, af2)
    # fig2 is owned by another worker; do not regenerate fig2_directed_evo_divergence.
    # stats["fig2"] = fig2(load_lineage())
    landscape, curves = receptor_landscape()
    stats["fig3"] = fig3(landscape, curves)
    stats["fig4"] = fig4(load_literature(), funnel, cascade)
    # write_gallery(stats)  # docs/04_VISUALIZATION_GALLERY.md is owned by another worker.
    blob = json.dumps(stats, ensure_ascii=False, indent=2)
    assert_no_leak(blob, "stats json")
    STATS_PATH.write_text(blob + "\n", encoding="utf-8")
    for key in ("fig1", "fig3", "fig4"):
        files = stats[key]["files"]
        print(f"{key} png={files['png_bytes']} pdf={files['pdf_bytes']} {files['png']}")

if __name__ == "__main__":
    main()
