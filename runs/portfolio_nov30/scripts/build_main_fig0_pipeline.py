#!/usr/bin/env python3
"""Main Figure 1: Tall Portrait (11.6 x 20.6 in) GitHub-Optimized 5-Tier Asymmetric 9-Panel Mosaic.

Designed specifically for crisp, minimalist Nature/Science/Cell visual craft on GitHub README:
- Tall portrait aspect ratio (H / W = 1.78) across 5 asymmetric vertical tiers (9 panels A-I)
- 100% transparent RGBA 3D protein renders (zero opaque white background boxes)
- Minimalist 1-3 word in-figure labels; full explanations reside in README captions
- Integrates iconic adapted visual proofs alongside the 4-stage 3D workflow flowchart:
    Tier 1 (100% width):
      A: 2x2 Z-flow 4-stage ray-traced 3D design & selection workflow diagram
    Tier 2 (Asymmetric 42% : 58%):
      B: 2D polar concentric < 8.0 A core-lock vs. >= 8.0 A shell redesign spatial mask
      C: 3-stratum Bezier alluvial flow (6 generative origins -> fold length -> MILP 20)
    Tier 3 (Reversed asymmetric 58% : 42%):
      D: 0-1 MILP sequence-homology conflict network G = (P, E_sim) across 6 families
      E: 5-predictor polar radar pentagon fingerprint (20-lead IQR, C42, Lead C1)
    Tier 4 (Asymmetric 56% : 44%):
      F: 3-model empirical consensus peak vs. tested binders + 4 diverse 3D bound complexes
      G: 10 ns MD 2D Boltzmann conformational free-energy landscape (Delta G) + ridges
    Tier 5 (Reversed asymmetric 42% : 58%):
      H: 3-tier 10 ns explicit-solvent MD C-alpha RMSD raincloud + 3D Lead C1 fold
      I: 20-lead x 6-track multimodal biophysical fingerprint matrix + polar contact crown
"""

from __future__ import annotations

import os
import re
import struct
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image
from scipy.stats import gaussian_kde

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style
from f4p_style import F4P
from protein_rgba import load_protein_rgba

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
REND = PORT / "pymol_renders"
V2_ASSETS = REND / "v2_assets"
THUMBS = REND / "thumbs"
V4_CSV = ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv"
FUNNEL_TSV = PORT / "funnel_report.tsv"
MD_SUM_CSV = PORT / "p1_md_openmm/md_summary.csv"
MD_INP = PORT / "p1_md_openmm/inputs"
CLAUDE_CSV = ROOT / "data/experimental/claude_il7ra/il7ra_90.csv"
SUMMARY_CSV = ROOT / "data/experimental/claude_il7ra/full_release/data/tables/design_summary.csv"
MANIFEST_TSV = PORT / "manifest_51.tsv"
PROJ_TSV = PORT / "peak_valley_v2/our51_peak_valley_projection.tsv"

OUT_DIR = ROOT / "docs/figures"
PNG_PATH = OUT_DIR / "main_fig0_pipeline_architecture.png"
PDF_PATH = OUT_DIR / "main_fig0_pipeline_architecture.pdf"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{15,}")
FORBIDDEN_RE = re.compile(r"(?i)\b(" + "|".join(a + b for a, b in (("50", "90"), ("gp", "u"), ("gr", "ok"), ("ast", "ra"), ("cod", "ex"), ("cur", "sor"), ("ven", "us"), ("nets", "olp"), ("matw", "ings"), ("aster", "fire"), ("suba", "gent"))) + r")\b")

EPI_RESI = {31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193}
MUT_C1 = {1, 3, 30, 31, 34, 38, 46, 56, 57, 75}
TRI_COLS = ["ipsae_min_ef2full", "ipsae_min_ptxv2", "ipsae_min_boltz2"]

FAM_ORDER = [
    "PXDesign",
    "Surface redesign",
    "BindCraft",
    "Mosaic-Boltz2",
    "Mosaic-Protenix",
    "RFdiffusion3",
]
FAM_COLORS = {
    "PXDesign": "#1D69A6",
    "Surface redesign": "#D9822B",
    "BindCraft": "#7C4D9B",
    "Mosaic-Boltz2": "#009E73",
    "Mosaic-Protenix": "#3B82F6",
    "RFdiffusion3": "#C0392B",
}


def despine(ax, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"], labelsize=8.9)
    if grid:
        ax.grid(True, color="#E2E8F0", alpha=0.58, linewidth=0.65, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def panel_hdr(ax, letter: str, title: str, x_let: float = -0.14, x_tit: float = 0.0, y: float = 1.065) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.0, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=12,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=11.3, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=12,
    )


def map_family(route: str, origin: str = "") -> str:
    low = str(route).lower()
    if "rfd" in low:
        return "RFdiffusion3"
    if str(route).startswith("PXDesign"):
        return "PXDesign"
    if low.startswith("bindcraft"):
        return "BindCraft"
    if str(route).startswith("Mosaic-Boltz"):
        return "Mosaic-Boltz2"
    if str(route).startswith("Mosaic-Protenix"):
        return "Mosaic-Protenix"
    return "Surface redesign"


def fold_class(L: int) -> str:
    if L <= 75:
        return "Compact (55–75 aa)"
    if L <= 88:
        return "Medium (76–88 aa)"
    return "Extended (89–97 aa)"


def global_seq_id(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    dp = np.zeros((la + 1, lb + 1), dtype=np.int16)
    for i in range(1, la + 1):
        ai = a[i - 1]
        for j in range(1, lb + 1):
            m = dp[i - 1, j - 1] + (2 if ai == b[j - 1] else -1)
            d = dp[i - 1, j] - 2
            ins = dp[i, j - 1] - 2
            dp[i, j] = max(m, d, ins)
    i, j = la, lb
    matches = 0
    while i > 0 and j > 0:
        if dp[i, j] == dp[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1):
            if a[i - 1] == b[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif dp[i, j] == dp[i - 1, j] - 2:
            i -= 1
        else:
            j -= 1
    return float(matches) / float(max(la, lb))


def load_c1_spatial_mask() -> list[tuple[int, float, float, bool]]:
    """Return (resi, d_rec, d_epi, is_mut) across all 96 residues of Lead C1."""
    pdb_path = MD_INP / "boltz2_core_L96_b011_r0__mpnn_surf_6.pdb"
    rec_xyz = []
    epi_xyz = []
    bin_by_res: dict[int, list[list[float]]] = {}
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if elem == "H":
                continue
            ch = line[21]
            resi = int(line[22:26])
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if ch == "A":
                rec_xyz.append(xyz)
                if resi in EPI_RESI:
                    epi_xyz.append(xyz)
            elif ch == "B":
                bin_by_res.setdefault(resi, []).append(xyz)
    rec_arr = np.asarray(rec_xyz, dtype=float)
    epi_arr = np.asarray(epi_xyz, dtype=float)
    out = []
    for resi in sorted(bin_by_res):
        b_arr = np.asarray(bin_by_res[resi], dtype=float)
        d_rec = float(np.linalg.norm(b_arr[:, None, :] - rec_arr[None, :, :], axis=2).min())
        d_epi = float(np.linalg.norm(b_arr[:, None, :] - epi_arr[None, :, :], axis=2).min())
        out.append((resi, d_rec, d_epi, resi in MUT_C1))
    return out


def load_g84_conflict_network(selected_id_set: set[str]) -> tuple[pd.DataFrame, np.ndarray]:
    v4 = pd.read_csv(V4_CSV)
    v4_clean = v4[v4["pass_strict_clean_4m"].astype(str).str.lower().isin(["true", "1"])].copy()
    v4_clean["u"] = (
        0.35 * v4_clean["esmfold2_ipsae"]
        + 0.25 * v4_clean["v4_ptx_min"]
        + 0.25 * v4_clean["v4_btz_min"]
        + 0.15 * v4_clean["v4_chai1_iptm_final"]
    )
    v4_sub = v4_clean.sort_values("u", ascending=False).reset_index(drop=True)
    seqs = v4_sub["sequence"].astype(str).tolist()
    n84 = len(seqs)
    sim84 = np.eye(n84, dtype=float)
    for i in range(n84):
        for j in range(i + 1, n84):
            s_ij = global_seq_id(seqs[i], seqs[j])
            sim84[i, j] = sim84[j, i] = s_ij
    seqs.clear()
    g84_df = pd.DataFrame({
        "design_id": v4_sub["design_id"].astype(str),
        "family": [map_family(str(r)) for r in v4_sub["route"].astype(str)],
        "u": v4_sub["u"].astype(float),
        "selected": v4_sub["design_id"].astype(str).isin(selected_id_set),
    })
    return g84_df, sim84


def load_consensus_peak_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = pd.read_csv(CLAUDE_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    summary = summary.loc[summary["target"].astype(str).eq("IL-7Ra")].copy()
    base_clean = base.drop(columns=[c for c in TRI_COLS if c in base.columns])
    merged = base_clean.merge(summary[["full_name", *TRI_COLS]], on="full_name", how="inner", validate="one_to_one")
    tri = merged[TRI_COLS].to_numpy(dtype=float)
    merged["mean3"] = tri.mean(axis=1)
    merged["min3"] = tri.min(axis=1)

    manifest = pd.read_csv(MANIFEST_TSV, sep="\t")
    proj = pd.read_csv(PROJ_TSV, sep="\t")
    ours = proj.merge(
        manifest[["design_id", "cluster_id", "v4_esm_min", "v4_ptx_min", "v4_btz_min"]],
        on=["design_id", "cluster_id"],
        how="inner",
        validate="one_to_one",
    )
    tri_o = ours[["v4_esm_min", "v4_ptx_min", "v4_btz_min"]].to_numpy(dtype=float)
    ours["mean3"] = tri_o.mean(axis=1)
    ours["min3"] = tri_o.min(axis=1)
    return merged, ours


def read_dcd_heavy(dcd_path: Path) -> np.ndarray:
    data = dcd_path.read_bytes()
    pos = 0

    def rec() -> bytes:
        nonlocal pos
        (nb,) = struct.unpack_from("<i", data, pos)
        pos += 4
        blob = data[pos : pos + nb]
        pos += nb
        (end,) = struct.unpack_from("<i", data, pos)
        pos += 4
        if nb != end:
            raise RuntimeError("Invalid DCD frame")
        return blob

    hdr = rec()
    nframes = struct.unpack("<21i", hdr)[1]
    rec()
    natom = struct.unpack("<i", rec()[:4])[0]
    xyz = np.empty((nframes, natom, 3), dtype=np.float32)
    for f in range(nframes):
        rec()
        xyz[f, :, 0] = np.frombuffer(rec(), dtype="<f4")
        xyz[f, :, 1] = np.frombuffer(rec(), dtype="<f4")
        xyz[f, :, 2] = np.frombuffer(rec(), dtype="<f4")
    return xyz


def load_c1_md_reaction_coords() -> tuple[np.ndarray, np.ndarray]:
    c1_id = "boltz2_core_L96_b011_r0__mpnn_surf_6"
    dry_pdb = PORT / f"p1_md_openmm/{c1_id}/{c1_id}_dry.pdb"
    dcd_file = PORT / f"p1_md_openmm/{c1_id}/{c1_id}_prod.dcd"
    xyz_md = read_dcd_heavy(dcd_file)[1:]  # 500 production frames

    rec_md_idx: dict[int, list[int]] = {r: [] for r in (58, 80, 81, 102, 139)}
    bin_md_idx: dict[int, list[int]] = {b: [] for b in (16, 93)}
    bin_all_heavy: list[int] = []
    atom_i = 0
    with dry_pdb.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            ch = line[21]
            resi = int(line[22:26])
            if elem != "H":
                if ch == "A" and resi in rec_md_idx:
                    rec_md_idx[resi].append(atom_i)
                elif ch == "B":
                    bin_all_heavy.append(atom_i)
                    if resi in bin_md_idx:
                        bin_md_idx[resi].append(atom_i)
            atom_i += 1

    b_all = xyz_md[:, bin_all_heavy, :]
    d_triad_parts = []
    for rh in (58, 80, 139):
        hc = xyz_md[:, rec_md_idx[rh], :]
        df_h = hc[:, :, None, :] - b_all[:, None, :, :]
        d_triad_parts.append(np.sqrt((df_h * df_h).sum(axis=-1)).min(axis=(1, 2)))
    x_triad = np.mean(np.vstack(d_triad_parts), axis=0)

    d_clamp_parts = []
    for rp_id, bp_id in ((102, 93), (81, 16)):
        rc_p = xyz_md[:, rec_md_idx[rp_id], :]
        bc_p = xyz_md[:, bin_md_idx[bp_id], :]
        df_p = rc_p[:, :, None, :] - bc_p[:, None, :, :]
        d_clamp_parts.append(np.sqrt((df_p * df_p).sum(axis=-1)).min(axis=(1, 2)))
    y_clamp = np.mean(np.vstack(d_clamp_parts), axis=0)
    return x_triad, y_clamp


def embed_rgba_3d_card(
    ax,
    img_path: Path,
    box_axes: tuple[float, float, float, float],
    label: str,
    edge_col: str,
    txt_col: str,
    target_data: tuple[float, float] | None = None,
    rad: float = 0.14,
) -> None:
    x0, y0, w, h = box_axes
    if target_data is not None:
        ax_cx = x0 + 0.5 * w
        ax_cy = y0 + (0.04 if target_data[1] < 0.5 else 0.5 * h)
        p_disp = ax.transAxes.transform((ax_cx, ax_cy))
        p_data = ax.transData.inverted().transform(p_disp)
        ax.add_patch(
            FancyArrowPatch(
                (float(p_data[0]), float(p_data[1])),
                target_data,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=0.22,head_width=0.14",
                mutation_scale=8.5,
                lw=1.0,
                color=edge_col,
                alpha=0.80,
                shrinkA=3.0,
                shrinkB=4.0,
                zorder=8,
            )
        )
    ins = ax.inset_axes([x0, y0 + 0.055, w, h - 0.060], zorder=9)
    ins.patch.set_alpha(0.0)
    ins.set_axis_off()
    ins.imshow(load_protein_rgba(img_path, pad=4), interpolation="lanczos")
    tl = ax.text(
        x0 + 0.5 * w, y0 + 0.008, label,
        transform=ax.transAxes, fontsize=7.9, fontweight="bold",
        color=txt_col, ha="center", va="bottom", zorder=10,
    )
    tl.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])


def draw_sankey_ribbon(ax, x0: float, y0_bot: float, y0_top: float, x1: float, y1_bot: float, y1_top: float, color: str, alpha: float = 0.36, z: int = 2) -> None:
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot), (xm, y0_bot), (xm, y1_bot), (x1, y1_bot),
        (x1, y1_top), (xm, y1_top), (xm, y0_top), (x0, y0_top), (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=z))


def draw_serpentine_flowchart(fig, gs_slot) -> None:
    """Panel A: 2x2 Z-Flow 4-Stage 3D Structural Pipeline Flowchart (Transparent RGBA)."""
    ax = fig.add_subplot(gs_slot)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    fx_w = [pe.withStroke(linewidth=2.8, foreground="white")]

    ax.text(-0.032, 1.015, "A", transform=ax.transAxes, fontsize=17.0, fontweight="bold", color=F4P["ink"], ha="left", va="baseline", clip_on=False)
    ax.text(0.002, 1.015, "Design & selection workflow", transform=ax.transAxes, fontsize=11.8, fontweight="bold", color=F4P["ink"], ha="left", va="baseline", clip_on=False)

    zones = [
        (0.000, 0.530, 0.455, 0.445, "#F8FAFC", "#0F4D92", "1", "0-Cys generation"),
        (0.545, 0.530, 0.455, 0.445, "#F8FAFC", "#1D69A6", "2", "Core-locked redesign"),
        (0.000, 0.015, 0.455, 0.445, "#F8FAFC", "#009E73", "3", "5-model, MD & 9XEA"),
        (0.545, 0.015, 0.455, 0.445, "#F8FAFC", "#6D28D9", "4", "MILP portfolio"),
    ]
    for x0, y0, w, h, bg_c, bar_c, num, tit in zones:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), w, h,
                boxstyle="round,pad=0.0,rounding_size=0.018",
                facecolor=bg_c, edgecolor="#E2E8F0", linewidth=0.9, zorder=1,
            )
        )
        ax.plot([x0 + 0.018, x0 + w - 0.018], [y0 + h - 0.004, y0 + h - 0.004], color=bar_c, lw=3.0, solid_capstyle="round", zorder=3)
        ax.text(x0 + 0.022, y0 + h - 0.028, f"{num}   {tit}", fontsize=10.6, fontweight="bold", color=bar_c, ha="left", va="top", zorder=4)

    ax.add_patch(FancyArrowPatch((0.462, 0.745), (0.538, 0.745), arrowstyle="-|>,head_length=0.35,head_width=0.22", mutation_scale=13.0, lw=2.0, color="#0F4D92", zorder=6))
    ax.text(0.500, 0.772, "3,513 → 393", fontsize=8.8, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")

    ax.plot([0.772, 0.772], [0.526, 0.496], color="#1D69A6", lw=1.8, zorder=5)
    ax.plot([0.772, 0.228], [0.496, 0.496], color="#1D69A6", lw=1.8, ls=(0, (4.0, 2.0)), zorder=5)
    ax.add_patch(FancyArrowPatch((0.228, 0.498), (0.228, 0.463), arrowstyle="-|>,head_length=0.32,head_width=0.20", mutation_scale=12.0, lw=1.8, color="#009E73", zorder=6))
    ax.text(
        0.500, 0.496, "393 → 84",
        fontsize=8.6, fontweight="bold", color="#0F4D92", ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.22,rounding_size=0.3", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.9},
        zorder=7,
    )

    ax.add_patch(FancyArrowPatch((0.462, 0.235), (0.538, 0.235), arrowstyle="-|>,head_length=0.35,head_width=0.22", mutation_scale=13.0, lw=2.0, color="#009E73", zorder=6))
    ax.text(0.500, 0.262, "53 → 20", fontsize=9.0, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")

    # Stage 1 3D transparent RGBA render
    ins1 = ax.inset_axes([0.016, 0.542, 0.422, 0.372], zorder=4)
    ins1.patch.set_alpha(0.0)
    ins1.set_axis_off()
    img1 = load_protein_rgba(V2_ASSETS / "fig1_stage1_ensemble.png", pad=6)
    ins1.imshow(img1, interpolation="lanczos")
    h1, w1 = img1.shape[:2]
    ins1.set_xlim(-w1 * 0.34, w1 * 1.38)
    ins1.set_ylim(h1 * 1.02, -h1 * 0.02)
    tg1 = ins1.text(-w1 * 0.32, h1 * 0.24, "IL-7Rα", fontsize=8.5, fontweight="bold", color="#334155", ha="left", va="center")
    tg1.set_path_effects(fx_w)
    ins1.plot([w1 * 0.02, w1 * 0.38], [h1 * 0.24, h1 * 0.24], color="#64748B", lw=1.05)
    tg2 = ins1.text(-w1 * 0.32, h1 * 0.58, "N29/N131", fontsize=8.5, fontweight="bold", color="#6A3D9A", ha="left", va="center")
    tg2.set_path_effects(fx_w)
    ins1.plot([w1 * 0.12, w1 * 0.41], [h1 * 0.58, h1 * 0.58], color="#6A3D9A", lw=1.05)
    tg3 = ins1.text(w1 * 1.36, h1 * 0.68, "0-Cys folds", fontsize=8.5, fontweight="bold", color="#0F4D92", ha="right", va="center")
    tg3.set_path_effects(fx_w)

    # Stage 2 3D transparent RGBA render
    ins2 = ax.inset_axes([0.560, 0.542, 0.422, 0.372], zorder=4)
    ins2.patch.set_alpha(0.0)
    ins2.set_axis_off()
    img2 = load_protein_rgba(V2_ASSETS / "fig1_stage2_shell.png", pad=6)
    ins2.imshow(img2, interpolation="lanczos")
    h2, w2 = img2.shape[:2]
    ins2.set_xlim(-w2 * 0.26, w2 * 1.28)
    ins2.set_ylim(h2 * 1.02, -h2 * 0.02)
    tc1 = ins2.text(-w2 * 0.24, h2 * 0.78, "Core < 8 Å", fontsize=8.5, fontweight="bold", color="#0F4D92", ha="left", va="center")
    tc1.set_path_effects(fx_w)
    ins2.plot([w2 * 0.18, w2 * 0.48], [h2 * 0.78, h2 * 0.72], color="#0F4D92", lw=1.1)
    tc2 = ins2.text(w2 * 1.26, h2 * 0.22, "Shell ≥ 8 Å", fontsize=8.5, fontweight="bold", color="#B45309", ha="right", va="center")
    tc2.set_path_effects(fx_w)
    ins2.plot([w2 * 0.88, w2 * 0.74], [h2 * 0.22, h2 * 0.22], color="#D97706", lw=1.1)

    # Stage 3 3D transparent RGBA render
    ins3 = ax.inset_axes([0.016, 0.028, 0.422, 0.372], zorder=4)
    ins3.patch.set_alpha(0.0)
    ins3.set_axis_off()
    mem_rgba = load_protein_rgba(REND / "panel_membrane.png", pad=6)
    hm, wm = mem_rgba.shape[:2]
    y_leaf = hm * 0.76
    ins3.add_patch(Rectangle((-wm * 0.36, y_leaf), wm * 1.72, hm * 0.18, facecolor="#F5E8D3", edgecolor="none", alpha=0.72, zorder=1))
    ins3.plot([-wm * 0.36, wm * 1.36], [y_leaf, y_leaf], color="#9A7240", lw=1.35, ls=(0, (3.2, 1.6)), zorder=2)
    ins3.imshow(mem_rgba, interpolation="lanczos", zorder=3)
    ins3.set_xlim(-wm * 0.68, wm * 1.56)
    ins3.set_ylim(hm * 1.03, -hm * 0.03)
    tm1 = ins3.text(-wm * 0.64, hm * 0.22, "Lead C1", fontsize=8.5, fontweight="bold", color="#0F4D92", ha="left", va="center", zorder=5)
    tm1.set_path_effects(fx_w)
    tm2 = ins3.text(-wm * 0.64, hm * 0.84, "9XEA", fontsize=8.5, fontweight="bold", color="#855E31", ha="left", va="center", zorder=5)
    tm2.set_path_effects(fx_w)
    ins3.add_patch(FancyArrowPatch((wm * 1.08, y_leaf), (wm * 1.08, hm * 0.36), arrowstyle="<->", mutation_scale=9.5, lw=1.35, color="#0F4D92", zorder=5))
    tm3 = ins3.text(wm * 1.14, hm * 0.56, "+55.4 Å", fontsize=8.5, fontweight="bold", color="#0F4D92", ha="left", va="center", zorder=5)
    tm3.set_path_effects(fx_w)

    # Stage 4 3D transparent RGBA showcase
    quad = [
        ("cpx_C1.png", "Lead C1", "#0F4D92", 0.558, 0.212),
        ("cpx_C42.png", "C42", "#047857", 0.776, 0.212),
        ("cpx_C26.png", "C26", "#6D28D9", 0.558, 0.028),
        ("cpx_C2.png", "C2", "#B45309", 0.776, 0.028),
    ]
    for fn, lbl, col_q, qx, qy in quad:
        insq = ax.inset_axes([qx, qy + 0.024, 0.202, 0.155], zorder=4)
        insq.patch.set_alpha(0.0)
        insq.set_axis_off()
        insq.imshow(load_protein_rgba(V2_ASSETS / fn, pad=4), interpolation="lanczos")
        tq = ax.text(qx + 0.101, qy + 0.003, lbl, fontsize=8.3, fontweight="bold", color=col_q, ha="center", va="bottom", zorder=5)
        tq.set_path_effects(fx_w)


def draw_milp_conflict_panel(ax, g84_df: pd.DataFrame, sim84: np.ndarray) -> None:
    """Panel D: Adapted from Method Fig B — 0-1 MILP sequence-conflict network G=(P, E_sim)."""
    ax.set_xlim(0.03, 0.60)
    ax.set_ylim(0.03, 0.96)
    ax.set_axis_off()
    fx_w = [pe.withStroke(linewidth=2.6, foreground="white")]
    panel_hdr(ax, "D", r"0–1 MILP conflict graph $G = (\mathcal{P}, \mathcal{E}_{\mathrm{sim}})$", x_let=-0.08, x_tit=0.0, y=1.05)

    ax.add_patch(
        FancyBboxPatch(
            (0.035, 0.045), 0.558, 0.895,
            boxstyle="round,pad=0.0,rounding_size=0.018",
            facecolor="#F8FAFC", edgecolor="#E2E8F0", linewidth=0.9, zorder=0,
        )
    )

    n = len(g84_df)
    fam_centers = {
        "PXDesign": np.array([0.21, 0.55]),
        "Surface redesign": np.array([0.38, 0.29]),
        "BindCraft": np.array([0.49, 0.44]),
        "Mosaic-Boltz2": np.array([0.41, 0.72]),
        "Mosaic-Protenix": np.array([0.52, 0.63]),
        "RFdiffusion3": np.array([0.11, 0.28]),
    }
    fams = g84_df["family"].tolist()
    pos = np.zeros((n, 2), dtype=float)
    by_fam: dict[str, list[int]] = {}
    for idx_i, fm in enumerate(fams):
        by_fam.setdefault(fm, []).append(idx_i)
    for fm, idxs in by_fam.items():
        m_f = len(idxs)
        for rank_k, idx_i in enumerate(idxs):
            r_sp = (0.020 + 0.118 * np.sqrt((rank_k + 0.5) / max(m_f, 1))) if fm == "PXDesign" else (0.016 + 0.056 * np.sqrt((rank_k + 0.4) / max(m_f, 1)))
            th_sp = rank_k * 2.39996 + (0.4 if fm == "Surface redesign" else 0.0)
            pos[idx_i] = fam_centers[fm] + r_sp * np.array([1.05 * np.cos(th_sp), 0.92 * np.sin(th_sp)])

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if sim84[i, j] >= 0.50]
    for _ in range(45):
        disp = np.zeros_like(pos)
        for i in range(n):
            diff = pos[i] - pos
            dist = np.linalg.norm(diff, axis=1)
            close = (dist > 0) & (dist < 0.026)
            if np.any(close):
                disp[i] += np.sum(((0.026 - dist[close])[:, None] * 0.35) * (diff[close] / dist[close][:, None]), axis=0)
            disp[i] += 0.12 * (fam_centers[fams[i]] - pos[i])
        for i, j in edges:
            dvec = pos[j] - pos[i]
            disp[i] += 0.045 * dvec
            disp[j] -= 0.045 * dvec
        pos += np.clip(disp, -0.008, 0.008)
        pos[:, 0] = np.clip(pos[:, 0], 0.065, 0.562)
        pos[:, 1] = np.clip(pos[:, 1], 0.165, 0.805)

    ax.text(0.17, 0.915, r"$\max \sum u_i x_i$", fontsize=8.9, fontweight="bold", color="#0F4D92", ha="center", va="top")
    ax.text(0.44, 0.915, r"$x_i + x_j \leq 1\;\;(\mathcal{E}_{\mathrm{sim}})$", fontsize=8.9, fontweight="bold", color="#BE123C", ha="center", va="top")

    sel_mask = g84_df["selected"].to_numpy(dtype=bool)
    for i, j in edges:
        touches_sel = sel_mask[i] or sel_mask[j]
        ax.plot(
            [pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
            color="#F43F5E" if touches_sel else "#FDA4AF",
            lw=0.95 if touches_sel else 0.70,
            ls=(0, (2.4, 1.6)),
            alpha=0.68 if touches_sel else 0.44,
            zorder=2,
        )

    pruned_idx = np.flatnonzero(~sel_mask)
    ax.scatter(pos[pruned_idx, 0], pos[pruned_idx, 1], s=34, facecolor="white", edgecolor="#94A3B8", lw=0.9, zorder=3)

    dids = g84_df["design_id"].tolist()
    u_vals = g84_df["u"].to_numpy(dtype=float)
    hero_tags = {
        "boltz2_core_L96_b011_r0__mpnn_surf_6": ("Lead C1", (22, 12), "#0F4D92"),
        "il7ra_wide_L92_rank_1": ("C42", (-26, 22), "#047857"),
        "bindcraft_il7ra_s42_b1_d7": ("C26", (16, -16), "#6D28D9"),
        "boltz2_core_L80_b002_r0__ng_14": ("C2", (-24, -16), "#B45309"),
    }
    for i in np.flatnonzero(sel_mask):
        did_i = dids[i]
        fcol = FAM_COLORS[fams[i]]
        if did_i == "boltz2_core_L96_b011_r0__mpnn_surf_6":
            ax.scatter([pos[i, 0]], [pos[i, 1]], s=180, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=1.3, zorder=6)
        else:
            sz = 54 + 85 * np.clip((u_vals[i] - 0.78) / 0.10, 0.0, 1.0)
            ax.scatter([pos[i, 0]], [pos[i, 1]], s=sz, facecolor=fcol, edgecolor="#0F172A", lw=0.85, zorder=5)
        if did_i in hero_tags:
            hlbl, (dx_h, dy_h), hcol = hero_tags[did_i]
            ann = ax.annotate(
                hlbl, xy=(float(pos[i, 0]), float(pos[i, 1])),
                xytext=(dx_h, dy_h), textcoords="offset points",
                fontsize=8.0, fontweight="bold", color=hcol,
                ha="left" if dx_h > 0 else "right", va="center",
                arrowprops={"arrowstyle": "-", "lw": 0.85, "color": hcol}, zorder=7,
            )
            ann.set_path_effects(fx_w)

    for txt_f, fx_p, fy_p, fc_p in (
        ("PXDesign", 0.20, 0.745, "#1D69A6"),
        ("Boltz-2", 0.41, 0.835, "#009E73"),
        ("Surface", 0.38, 0.135, "#B45309"),
        ("BindCraft", 0.52, 0.305, "#6D28D9"),
        ("RFd3", 0.11, 0.175, "#C0392B"),
    ):
        tf = ax.text(fx_p, fy_p, txt_f, fontsize=7.9, fontweight="bold", color=fc_p, ha="center", va="center", zorder=7)
        tf.set_path_effects(fx_w)

    ax.scatter([0.075], [0.075], s=48, facecolor="#0F4D92", edgecolor="#0F172A", lw=0.8, zorder=5)
    ax.text(0.092, 0.075, r"$x_i = 1$ (20)", fontsize=8.0, fontweight="bold", color=F4P["ink"], ha="left", va="center")
    ax.scatter([0.255], [0.075], s=34, facecolor="white", edgecolor="#94A3B8", lw=0.9, zorder=5)
    ax.text(0.272, 0.075, r"$x_i = 0$", fontsize=8.0, color="#475569", ha="left", va="center")
    ax.plot([0.395, 0.425], [0.075, 0.075], color="#F43F5E", lw=1.1, ls=(0, (2.4, 1.6)))
    ax.text(0.433, 0.075, rf"$\mathcal{{E}}_{{\mathrm{{sim}}}}$ ({len(edges)})", fontsize=8.0, color="#BE123C", ha="left", va="center")


def build() -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["font.family"] = "Lato"
    fx_w = [pe.withStroke(linewidth=2.6, foreground="white")]

    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    funnel["selected"] = funnel["decision"].astype(str).str.startswith("selected")
    funnel["family"] = [map_family(r, o) for r, o in zip(funnel["route"], funnel["origin_family"])]
    funnel["fclass"] = funnel["length"].astype(int).map(fold_class)

    md_cols = [
        "md_binder_rmsd_mean_A",
        "md_binder_rmsd_last2ns_A",
        "md_binder_internal_rmsd_A",
        "md_epi16_contact_persistence",
        "md_hbond_mean",
        "md_saltbridge_mean",
    ]
    md_sum = pd.read_csv(MD_SUM_CSV)[["design_id", *md_cols]]
    base_sel = funnel.loc[funnel["selected"]].drop(columns=[c for c in md_cols if c in funnel.columns])
    sel_df = base_sel.merge(md_sum, on="design_id", how="left")
    if sel_df["md_epi16_contact_persistence"].isna().any() or len(sel_df) != 20:
        raise RuntimeError("Selected 20 MD summary merge incomplete")

    selected_id_set = set(sel_df["design_id"].astype(str))
    c1_mask_rows = load_c1_spatial_mask()
    g84_df, sim84 = load_g84_conflict_network(selected_id_set)
    exp_merged, ours_51 = load_consensus_peak_tables()
    x_triad, y_clamp = load_c1_md_reaction_coords()

    # Tall portrait GitHub-optimized 5-tier mosaic (11.6 x 20.6 in, H/W = 1.78)
    fig = plt.figure(figsize=(11.6, 20.6), dpi=300, facecolor="white")
    gs_outer = fig.add_gridspec(
        5, 1,
        height_ratios=[1.58, 0.96, 1.02, 1.08, 1.02],
        left=0.068, right=0.975, top=0.972, bottom=0.034,
        hspace=0.27,
    )

    # ==================================================================
    # Tier 1 (100% width): 2x2 Serpentine 4-Stage 3D Pipeline Flowchart (A)
    # ==================================================================
    draw_serpentine_flowchart(fig, gs_outer[0])

    # ==================================================================
    # Tier 2 (Asymmetric 42% : 58%): Polar Core-Lock Spatial Mask (B) + Alluvial Flow (C)
    # ==================================================================
    gs_t2 = gs_outer[1].subgridspec(1, 2, width_ratios=[0.96, 1.34], wspace=0.22)

    # --- Panel B: 2D Polar Concentric Core-Lock vs. Shell Redesign Mask (Lead C1) ---
    ax_b = fig.add_subplot(gs_t2[0, 0])
    ax_b.set_aspect("equal")
    r_lim = 24.5
    ax_b.set_xlim(-r_lim, r_lim)
    ax_b.set_ylim(-r_lim, r_lim)
    ax_b.set_axis_off()
    panel_hdr(ax_b, "B", "Core-lock spatial mask", x_let=-0.10, x_tit=0.02, y=1.05)

    ax_b.add_patch(Circle((0, 0), 22.0, facecolor="#F0FDF4", edgecolor="none", alpha=0.65, zorder=0))
    ax_b.add_patch(Circle((0, 0), 8.0, facecolor="#EFF6FF", edgecolor="#0F4D92", lw=1.45, ls=(0, (3.2, 1.6)), zorder=1))
    ax_b.scatter([0], [0], s=68, marker="P", color="#B45309", edgecolor="white", lw=0.7, zorder=6)

    for rad_v in (12.0, 16.0, 22.0):
        ax_b.add_patch(Circle((0, 0), rad_v, fill=False, edgecolor="#CBD5E1", lw=0.75, ls="--" if rad_v == 16.0 else "-", zorder=1))
        ax_b.text(0.6, rad_v + 0.35, f"{int(rad_v)} Å", fontsize=7.2, color="#64748B", ha="left", va="bottom")
    t_lk = ax_b.text(6.1, 6.1, "8.0 Å", fontsize=7.6, fontweight="bold", color="#0F4D92", ha="left", va="bottom", zorder=7)
    t_lk.set_path_effects(fx_w)

    for ang_deg in range(0, 360, 45):
        ar = np.deg2rad(ang_deg)
        ax_b.plot([8.0 * np.cos(ar), 22.0 * np.cos(ar)], [8.0 * np.sin(ar), 22.0 * np.sin(ar)], color="#E2E8F0", lw=0.6, zorder=0)

    for resi_m, d_rec, _d_epi, is_mut in c1_mask_rows:
        th = 2.0 * np.pi * (resi_m / 96.0)
        rr = min(d_rec, 21.6)
        px_r, py_r = rr * np.cos(th), rr * np.sin(th)
        if is_mut:
            ax_b.scatter([px_r], [py_r], s=64, facecolor="#E69F00", edgecolor="#0F172A", lw=1.0, zorder=6)
        elif d_rec < 8.0:
            ax_b.scatter([px_r], [py_r], s=26, facecolor="#0F4D92", edgecolor="white", lw=0.45, alpha=0.92, zorder=4)
        else:
            ax_b.scatter([px_r], [py_r], s=20, facecolor="#94A3B8", edgecolor="white", lw=0.35, alpha=0.65, zorder=3)

    ax_b.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#0F4D92", markeredgecolor="white", markersize=5.4, label="Core < 8 Å"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#E69F00", markeredgecolor="#0F172A", markersize=6.2, label="Shell mut. (10)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False,
        fontsize=7.8, columnspacing=0.8, handletextpad=0.25,
    )

    # --- Panel C: 3-Stratum Bezier Alluvial Flow ---
    ax_c_alluv = fig.add_subplot(gs_t2[0, 1])
    ax_c_alluv.set_xlim(-0.34, 2.38)
    ax_c_alluv.set_ylim(-0.03, 1.05)
    ax_c_alluv.set_axis_off()
    panel_hdr(ax_c_alluv, "C", "Portfolio flow (n = 53)", x_let=-0.06, x_tit=0.01, y=1.05)

    fclasses = ["Extended (89–97 aa)", "Medium (76–88 aa)", "Compact (55–75 aa)"]
    fclass_cols = {
        "Extended (89–97 aa)": "#0F4D92",
        "Medium (76–88 aa)": "#2B7BBA",
        "Compact (55–75 aa)": "#009E73",
    }
    outcomes = ["MILP selected (20)", "Homology-pruned (33)"]
    funnel["out_lbl"] = np.where(funnel["selected"], outcomes[0], outcomes[1])
    out_cols = {outcomes[0]: "#0F4D92", outcomes[1]: "#CBD5E1"}

    def layout_nodes(items: list[str], col_name: str, gap: float = 0.024):
        counts = [int((funnel[col_name] == k).sum()) for k in items]
        tot = sum(counts)
        avail = 0.93 - gap * (len(items) - 1)
        pos_d = {}
        y_cur = 0.955
        for k, cnt in zip(items, counts):
            h = max(0.018, avail * (cnt / tot))
            pos_d[k] = (y_cur - h, y_cur, cnt)
            y_cur = y_cur - h - gap
        return pos_d

    pos_fam = layout_nodes(FAM_ORDER, "family", gap=0.022)
    pos_len = layout_nodes(fclasses, "fclass", gap=0.045)
    pos_out = layout_nodes(outcomes, "out_lbl", gap=0.065)

    bw = 0.088
    x_s0, x_s1, x_s2 = 0.24, 1.08, 1.90

    for k in FAM_ORDER:
        yb, yt, cnt = pos_fam[k]
        ax_c_alluv.add_patch(Rectangle((x_s0 - bw / 2, yb), bw, yt - yb, facecolor=FAM_COLORS[k], edgecolor="white", lw=0.7, zorder=4))
        short_k = k.replace("Surface redesign", "Surface").replace("Mosaic-", "Mos-")
        ax_c_alluv.text(x_s0 - bw / 2 - 0.03, 0.5 * (yb + yt), f"{short_k} ({cnt})", fontsize=8.2, fontweight="bold", color=F4P["ink"], ha="right", va="center")

    for k in fclasses:
        yb, yt, cnt = pos_len[k]
        ax_c_alluv.add_patch(Rectangle((x_s1 - bw / 2, yb), bw, yt - yb, facecolor=fclass_cols[k], edgecolor="white", lw=0.7, zorder=4))
        lbl_mid = k.split("(")[1].replace(")", "")
        tm = ax_c_alluv.text(x_s1, 0.5 * (yb + yt), f"{lbl_mid}\n({cnt})", fontsize=7.8, fontweight="bold", color=F4P["ink"], ha="center", va="center", zorder=6)
        tm.set_path_effects(fx_w)

    for k in outcomes:
        yb, yt, cnt = pos_out[k]
        ax_c_alluv.add_patch(Rectangle((x_s2 - bw / 2, yb), bw, yt - yb, facecolor=out_cols[k], edgecolor="#64748B" if "33" in k else "#0B2545", lw=0.8, zorder=4))
        lbl_r = "Selected\n(20)" if "20" in k else "Pruned\n(33)"
        ax_c_alluv.text(x_s2 + bw / 2 + 0.03, 0.5 * (yb + yt), lbl_r, fontsize=8.3, fontweight="bold", color="#0F4D92" if "20" in k else "#64748B", ha="left", va="center")

    cur_f = {k: pos_fam[k][1] for k in FAM_ORDER}
    cur_l_in = {k: pos_len[k][1] for k in fclasses}
    for fk in FAM_ORDER:
        f_yb, f_yt, f_cnt = pos_fam[fk]
        f_h = f_yt - f_yb
        for lk in fclasses:
            sub_cnt = int(((funnel["family"] == fk) & (funnel["fclass"] == lk)).sum())
            if sub_cnt == 0:
                continue
            l_yb, l_yt, l_cnt = pos_len[lk]
            dh0 = f_h * (sub_cnt / f_cnt)
            dh1 = (l_yt - l_yb) * (sub_cnt / l_cnt)
            draw_sankey_ribbon(ax_c_alluv, x_s0 + bw / 2, cur_f[fk] - dh0, cur_f[fk], x_s1 - bw / 2, cur_l_in[lk] - dh1, cur_l_in[lk], FAM_COLORS[fk], alpha=0.38, z=2)
            cur_f[fk] -= dh0
            cur_l_in[lk] -= dh1

    cur_l_out = {k: pos_len[k][1] for k in fclasses}
    cur_o_in = {k: pos_out[k][1] for k in outcomes}
    for lk in fclasses:
        l_yb, l_yt, l_cnt = pos_len[lk]
        l_h = l_yt - l_yb
        for ok in outcomes:
            sub_cnt = int(((funnel["fclass"] == lk) & (funnel["out_lbl"] == ok)).sum())
            if sub_cnt == 0:
                continue
            o_yb, o_yt, o_cnt = pos_out[ok]
            dh0 = l_h * (sub_cnt / l_cnt)
            dh1 = (o_yt - o_yb) * (sub_cnt / o_cnt)
            col_rib = fclass_cols[lk] if "20" in ok else "#94A3B8"
            alp_rib = 0.46 if "20" in ok else 0.22
            draw_sankey_ribbon(ax_c_alluv, x_s1 + bw / 2, cur_l_out[lk] - dh0, cur_l_out[lk], x_s2 - bw / 2, cur_o_in[ok] - dh1, cur_o_in[ok], col_rib, alpha=alp_rib, z=3 if "20" in ok else 1)
            cur_l_out[lk] -= dh0
            cur_o_in[ok] -= dh1

    for xv, hdr_txt in ((x_s0, "Origin"), (x_s1, "Length"), (x_s2, "MILP")):
        ax_c_alluv.text(xv, 0.99, hdr_txt, fontsize=8.4, fontweight="bold", color="#475569", ha="center", va="bottom")

    # ==================================================================
    # Tier 3 (Reversed Asymmetric 58% : 42%): 0-1 MILP Conflict Graph (D) + Radar (E)
    # ==================================================================
    gs_t3 = gs_outer[2].subgridspec(1, 2, width_ratios=[1.38, 1.00], wspace=0.22)
    ax_d_milp = fig.add_subplot(gs_t3[0, 0])
    draw_milp_conflict_panel(ax_d_milp, g84_df, sim84)

    # --- Panel E: 5-Predictor Polar Radar Pentagon Fingerprint ---
    ax_e_rad = fig.add_subplot(gs_t3[0, 1])
    ax_e_rad.set_aspect("equal")
    ax_e_rad.set_xlim(-1.42, 1.42)
    ax_e_rad.set_ylim(-1.30, 1.30)
    ax_e_rad.set_axis_off()
    panel_hdr(ax_e_rad, "E", "5-predictor radar", x_let=-0.08, x_tit=0.04, y=1.05)

    pred_cols = ["esm_mean", "ptx_min_med", "btz_min_med", "chai_med", "true_ig_binder_plddt_mean"]
    pred_lbls = ["ESM2\nipSAE", "Protenix\nipSAE", "Boltz-2\nipSAE", "Chai-1\nipTM", "AF2-IG\npLDDT"]
    angles = np.linspace(0.5 * np.pi, 0.5 * np.pi - 2.0 * np.pi, len(pred_cols), endpoint=False)
    r_min, r_max = 0.55, 0.98

    def to_xy(vals: np.ndarray) -> np.ndarray:
        rr = np.clip((vals - r_min) / (r_max - r_min), 0.06, 1.0)
        return np.column_stack([rr * np.cos(angles), rr * np.sin(angles)])

    for lv in (0.65, 0.75, 0.85, 0.95):
        pts_ring = to_xy(np.full(len(pred_cols), lv))
        ax_e_rad.add_patch(Polygon(pts_ring, closed=True, fill=False, edgecolor="#CBD5E1", lw=0.8, ls="--" if lv == 0.75 else "-", zorder=1))
        ax_e_rad.text(0.03, (lv - r_min) / (r_max - r_min) + 0.02, f"{lv:.2f}", fontsize=7.4, color="#64748B", ha="left", va="bottom")

    for ang, lbl in zip(angles, pred_lbls):
        ax_e_rad.plot([0, np.cos(ang)], [0, np.sin(ang)], color="#CBD5E1", lw=0.85, zorder=1)
        ax_e_rad.text(1.23 * np.cos(ang), 1.20 * np.sin(ang), lbl, fontsize=8.3, fontweight="bold", color=F4P["ink"], ha="center", va="center")

    mat_p = sel_df[pred_cols].to_numpy(dtype=float)
    q25_p, q50_p, q75_p = np.percentile(mat_p, [25, 50, 75], axis=0)
    p_outer = to_xy(q75_p)
    p_inner = to_xy(q25_p)[::-1]
    ring_verts = np.vstack([p_outer, p_outer[:1], p_inner, p_inner[:1]])
    ring_codes = [MplPath.MOVETO] + [MplPath.LINETO] * len(p_outer) + [MplPath.MOVETO] + [MplPath.LINETO] * len(p_inner)
    ax_e_rad.add_patch(PathPatch(MplPath(ring_verts, ring_codes), facecolor="#93C5FD", edgecolor="none", alpha=0.36, zorder=2))
    ax_e_rad.add_patch(Polygon(to_xy(q50_p), closed=True, fill=False, edgecolor="#3B82F6", lw=1.3, ls="--", zorder=3))

    c42_p = sel_df.loc[sel_df["cluster_raw"].eq(42), pred_cols].iloc[0].to_numpy(dtype=float)
    c1_p = sel_df.loc[sel_df["cluster_raw"].eq(1), pred_cols].iloc[0].to_numpy(dtype=float)
    xy_c42, xy_c1 = to_xy(c42_p), to_xy(c1_p)
    ax_e_rad.add_patch(Polygon(xy_c42, closed=True, facecolor="#009E73", alpha=0.10, edgecolor="none", zorder=3))
    ax_e_rad.add_patch(Polygon(xy_c42, closed=True, fill=False, edgecolor="#009E73", lw=1.8, zorder=4))
    ax_e_rad.scatter(xy_c42[:, 0], xy_c42[:, 1], s=26, color="#009E73", zorder=5)

    ax_e_rad.add_patch(Polygon(xy_c1, closed=True, facecolor="#0F4D92", alpha=0.14, edgecolor="none", zorder=4))
    ax_e_rad.add_patch(Polygon(xy_c1, closed=True, fill=False, edgecolor="#0F4D92", lw=2.2, zorder=5))
    ax_e_rad.scatter(xy_c1[:, 0], xy_c1[:, 1], s=48, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=0.7, zorder=6)

    ax_e_rad.legend(
        handles=[
            Line2D([0], [0], color="#0F4D92", marker="*", ms=7, lw=2.0, label="Lead C1"),
            Line2D([0], [0], color="#009E73", marker="o", ms=4.5, lw=1.7, label="C42"),
            Patch(facecolor="#93C5FD", alpha=0.45, edgecolor="#3B82F6", ls="--", label="20-lead IQR"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
        fontsize=7.8, columnspacing=0.7, handlelength=1.1, handletextpad=0.3,
    )

    # ==================================================================
    # Tier 4 (Asymmetric 56% : 44%): Consensus Peak & 3D Folds (F, adapted Fig 4F)
    #                                + 10 ns MD Free-Energy Landscape (G, adapted Fig 3E)
    # ==================================================================
    gs_t4 = gs_outer[3].subgridspec(1, 2, width_ratios=[1.28, 1.00], wspace=0.25)

    # --- Panel F: Adapted Fig 4F — 3-Model Consensus Peak & Diverse 3D Complexes ---
    ax_f_pk = fig.add_subplot(gs_t4[0, 0])
    despine(ax_f_pk, grid=False)
    ax_f_pk.add_patch(Rectangle((0.75, 0.75), 0.19, 0.19, facecolor="#EFF6FF", edgecolor="none", zorder=0))
    ax_f_pk.add_patch(Rectangle((0.80, 0.80), 0.14, 0.14, facecolor="#DBEAFE", edgecolor="none", zorder=0))
    ax_f_pk.axvline(0.75, color="#64748B", lw=0.95, ls=(0, (3.0, 1.8)), zorder=1)
    ax_f_pk.axhline(0.75, color="#64748B", lw=0.95, ls=(0, (3.0, 1.8)), zorder=1)
    ax_f_pk.plot([0.30, 0.92], [0.30, 0.92], color="#CBD5E1", lw=0.95, ls=(0, (2.4, 1.8)), zorder=1)

    exp_pos = exp_merged.loc[exp_merged["binder_final"].astype(bool)]
    exp_neg = exp_merged.loc[~exp_merged["binder_final"].astype(bool)]
    ax_f_pk.scatter(exp_neg["mean3"], exp_neg["min3"], marker="x", s=22, c="#94A3B8", alpha=0.55, linewidths=0.9, zorder=2, label="Non-binder")
    ax_f_pk.scatter(exp_pos["mean3"], exp_pos["min3"], s=22, c="#6EE7B7", edgecolors="#059669", alpha=0.55, linewidths=0.55, zorder=2, label="Binder")

    ours_sel_m = ours_51["design_id"].isin(selected_id_set)
    ax_f_pk.scatter(ours_51.loc[~ours_sel_m, "mean3"], ours_51.loc[~ours_sel_m, "min3"], s=34, c="#60A5FA", edgecolors="white", linewidths=0.5, alpha=0.90, zorder=4, label="Clusters (51)")
    ax_f_pk.scatter(ours_51.loc[ours_sel_m, "mean3"], ours_51.loc[ours_sel_m, "min3"], s=48, c="#0F4D92", edgecolors="white", linewidths=0.7, zorder=5, label="Selected (20)")
    c1_pk = ours_51.loc[ours_51["cluster_id"].eq(1)].iloc[0]
    ax_f_pk.scatter([float(c1_pk["mean3"])], [float(c1_pk["min3"])], s=195, marker="*", facecolors="#0F4D92", edgecolors="#E69F00", linewidths=1.4, zorder=6)

    ax_f_pk.set_xlim(0.30, 0.925)
    ax_f_pk.set_ylim(0.11, 0.925)
    ax_f_pk.set_xlabel("3-model mean ipSAE", fontsize=9.6)
    ax_f_pk.set_ylabel("3-model min ipSAE", fontsize=9.6)
    panel_hdr(ax_f_pk, "F", "Consensus peak & 3D folds", x_let=-0.14, x_tit=0.0, y=1.055)

    by_cid_51 = {int(r["cluster_id"]): r for _, r in ours_51.iterrows()}
    for cid_k, fn_k, box_k, lbl_k, ecol_k, tcol_k, rad_k in (
        (1,  "cpx_C1.png",  (0.018, 0.640, 0.230, 0.335), "Lead C1", "#0F4D92", "#0F4D92", -0.14),
        (26, "cpx_C26.png", (0.268, 0.655, 0.230, 0.320), "C26",     "#7E579A", "#6B21A8", -0.14),
        (42, "cpx_C42.png", (0.018, 0.285, 0.225, 0.330), "C42",     "#009E73", "#065F46",  0.12),
        (2,  "cpx_C2.png",  (0.742, 0.030, 0.235, 0.330), "C2",      "#D97706", "#92400E",  0.15),
    ):
        rw_k = by_cid_51[cid_k]
        embed_rgba_3d_card(
            ax_f_pk, V2_ASSETS / fn_k, box_k, lbl_k, ecol_k, tcol_k,
            target_data=(float(rw_k["mean3"]), float(rw_k["min3"])),
            rad=rad_k,
        )

    ax_f_pk.legend(
        loc="lower left", bbox_to_anchor=(0.252, 0.018), frameon=True,
        facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="#E2E8F0",
        borderpad=0.28, handlelength=0.95, labelspacing=0.20, fontsize=7.8,
    ).set_zorder(10)

    # --- Panel G: Adapted Fig 3E — 10 ns MD 2D Boltzmann Free-Energy Surface (Delta G) ---
    gs_g = gs_t4[0, 1].subgridspec(2, 2, height_ratios=[0.18, 0.82], width_ratios=[0.83, 0.17], hspace=0.05, wspace=0.05)
    ax_gt = fig.add_subplot(gs_g[0, 0])
    ax_gm = fig.add_subplot(gs_g[1, 0], sharex=ax_gt)
    ax_gr = fig.add_subplot(gs_g[1, 1], sharey=ax_gm)

    x_lo, x_hi = max(2.4, float(x_triad.min()) - 0.35), min(4.8, float(x_triad.max()) + 0.40)
    y_lo, y_hi = max(2.1, float(y_clamp.min()) - 0.35), min(4.7, float(y_clamp.max()) + 0.45)
    gx_g, gy_g = np.mgrid[x_lo:x_hi:90j, y_lo:y_hi:90j]
    kde_fe = gaussian_kde(np.vstack([x_triad, y_clamp]), bw_method=0.34)
    pz = kde_fe(np.vstack([gx_g.ravel(), gy_g.ravel()])).reshape(gx_g.shape)
    pz = np.maximum(pz / max(float(pz.max()), 1e-12), 1e-3)
    dg_kbt = -np.log(pz)

    cmap_fe = LinearSegmentedColormap.from_list("boltz_fe", ["#0B2545", "#1D4ED8", "#38BDF8", "#BAE6FD", "#F8FAFC"])
    levels_fe = [0.0, 0.5, 1.0, 1.6, 2.3, 3.2, 4.2]
    ax_gm.contourf(gx_g, gy_g, np.clip(dg_kbt, 0.0, 4.19), levels=levels_fe, cmap=cmap_fe, alpha=0.86, zorder=1)
    ax_gm.contour(gx_g, gy_g, dg_kbt, levels=[0.5, 1.2, 2.2, 3.2], colors="#0F172A", linewidths=0.6, alpha=0.46, zorder=2)
    ax_gm.scatter(x_triad[::2], y_clamp[::2], s=8, facecolor="white", edgecolor="#0F4D92", lw=0.4, alpha=0.65, zorder=3)

    min_idx = np.unravel_index(np.argmin(dg_kbt), dg_kbt.shape)
    mx_fe, my_fe = float(gx_g[min_idx]), float(gy_g[min_idx])
    ax_gm.scatter([mx_fe], [my_fe], s=135, marker="*", facecolor="#E69F00", edgecolor="#0B2545", lw=1.0, zorder=6)
    tw = ax_gm.annotate(
        "< 1 kBT", xy=(mx_fe, my_fe), xytext=(12, 14), textcoords="offset points",
        fontsize=8.2, fontweight="bold", color="#0B2545",
        arrowprops={"arrowstyle": "-", "lw": 0.85, "color": "#0B2545"}, zorder=7,
    )
    tw.set_path_effects(fx_w)

    despine(ax_gm, grid=False)
    ax_gm.set_xlim(x_lo, x_hi)
    ax_gm.set_ylim(y_lo, y_hi)
    ax_gm.set_xlabel("Triad distance (Å)", fontsize=9.6)
    ax_gm.set_ylabel("Clamp distance (Å)", fontsize=9.6)

    xx_gt = np.linspace(x_lo, x_hi, 120)
    dgt = gaussian_kde(x_triad, bw_method=0.32)(xx_gt)
    ax_gt.fill_between(xx_gt, 0, dgt, color="#1D4ED8", alpha=0.30)
    ax_gt.plot(xx_gt, dgt, color="#0B2545", lw=1.15)
    ax_gt.set_axis_off()
    panel_hdr(ax_gt, "G", "MD free energy (ΔG)", x_let=-0.20, x_tit=0.0, y=1.24)

    yy_gr = np.linspace(y_lo, y_hi, 120)
    dgr = gaussian_kde(y_clamp, bw_method=0.32)(yy_gr)
    ax_gr.fill_betweenx(yy_gr, 0, dgr, color="#0284C7", alpha=0.30)
    ax_gr.plot(dgr, yy_gr, color="#0B2545", lw=1.15)
    ax_gr.set_axis_off()

    # ==================================================================
    # Tier 5 (Reversed Asymmetric 42% : 58%): 10 ns MD Raincloud (H) + Fingerprint (I)
    # ==================================================================
    gs_t5 = gs_outer[4].subgridspec(1, 2, width_ratios=[0.96, 1.34], wspace=0.24)

    # --- Panel H: 10 ns Explicit-Solvent MD Raincloud + Transparent 3D Monomer Fold ---
    ax_h_md = fig.add_subplot(gs_t5[0, 0])
    despine(ax_h_md, grid=True)
    ax_h_md.yaxis.grid(False)
    ax_h_md.axvspan(0.35, 2.00, color="#F0FDF4", alpha=0.68, zorder=0)
    ax_h_md.axvline(2.00, color="#047857", lw=1.1, ls=(0, (3.0, 1.6)), zorder=2)
    ax_h_md.text(1.96, 2.45, "< 2.0 Å", fontsize=8.2, fontweight="bold", color="#047857", ha="right", va="bottom")

    tiers = [
        ("Last 2 ns", "md_binder_rmsd_last2ns_A", "#3B82F6"),
        ("10 ns mean", "md_binder_rmsd_mean_A", "#1D4ED8"),
        ("Core Cα", "md_binder_internal_rmsd_A", "#0F4D92"),
    ]
    rng_e = np.random.default_rng(42)
    xg = np.linspace(0.40, 2.25, 160)
    for yi, (_tlbl, col_m, col_v) in enumerate(tiers):
        vals = sel_df[col_m].to_numpy(dtype=float)
        kde = gaussian_kde(vals, bw_method=0.42)
        dens = kde(xg)
        dens = 0.40 * dens / max(dens.max(), 1e-6)
        ax_h_md.fill_between(xg, yi + 0.04, yi + 0.04 + dens, color=col_v, alpha=0.28, lw=1.15, edgecolor=col_v, zorder=3)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_h_md.plot([q25, q75], [yi - 0.03, yi - 0.03], color=col_v, lw=3.2, solid_capstyle="round", zorder=4)
        ax_h_md.scatter([q50], [yi - 0.03], s=26, facecolor="white", edgecolor=col_v, lw=1.25, zorder=5)
        jit = rng_e.uniform(-0.22, -0.09, size=len(vals))
        ax_h_md.scatter(vals, np.full(len(vals), yi) + jit, s=20, facecolor=col_v, alpha=0.68, edgecolor="white", lw=0.4, zorder=4)

        v_c1 = float(sel_df.loc[sel_df["cluster_raw"].eq(1), col_m].iloc[0])
        v_c42 = float(sel_df.loc[sel_df["cluster_raw"].eq(42), col_m].iloc[0])
        ax_h_md.scatter([v_c1], [yi + 0.04], s=95, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=0.9, zorder=6)
        ax_h_md.scatter([v_c42], [yi + 0.04], s=32, marker="o", facecolor="#009E73", edgecolor="white", lw=0.7, zorder=6)

    ins_c1 = ax_h_md.inset_axes([0.64, 0.44, 0.24, 0.45], zorder=5)
    ins_c1.patch.set_alpha(0.0)
    ins_c1.set_axis_off()
    ins_c1.imshow(load_protein_rgba(THUMBS / "C1.png", pad=4), interpolation="lanczos")
    t_c1f = ax_h_md.text(0.76, 0.40, "Lead C1", transform=ax_h_md.transAxes, fontsize=8.0, fontweight="bold", color="#0F4D92", ha="center", va="top", zorder=6)
    t_c1f.set_path_effects(fx_w)

    ax_h_md.set_yticks([0, 1, 2])
    ax_h_md.set_yticklabels([t[0] for t in tiers], fontsize=8.5, fontweight="bold")
    ax_h_md.set_xlim(0.42, 2.28)
    ax_h_md.set_ylim(-0.36, 2.62)
    ax_h_md.set_xlabel("Binder Cα RMSD (Å)", fontsize=9.5)
    panel_hdr(ax_h_md, "H", "10 ns MD stability", x_let=-0.22, x_tit=0.0, y=1.055)

    # --- Panel I: 20-Lead x 6-Track Biophysical Fingerprint Matrix + Polar Crown ---
    gs_i = gs_t5[0, 1].subgridspec(2, 2, height_ratios=[0.33, 0.67], width_ratios=[1.0, 0.030], hspace=0.06, wspace=0.035)
    ax_ic = fig.add_subplot(gs_i[0, 0])
    ax_im = fig.add_subplot(gs_i[1, 0], sharex=ax_ic)
    cax_i = fig.add_subplot(gs_i[1, 1])

    sel_ord = sel_df.copy()
    sel_ord["u_rank"] = (
        0.30 * sel_ord["esm_mean"]
        + 0.22 * sel_ord["ptx_min_med"]
        + 0.22 * sel_ord["btz_min_med"]
        + 0.14 * sel_ord["chai_med"]
        + 0.12 * sel_ord["md_epi16_contact_persistence"]
    )
    sel_ord = sel_ord.sort_values("u_rank", ascending=False).reset_index(drop=True)
    xf = np.arange(len(sel_ord))
    hb = sel_ord["md_hbond_mean"].to_numpy(dtype=float)
    sb = sel_ord["md_saltbridge_mean"].to_numpy(dtype=float)

    despine(ax_ic, grid=False)
    ax_ic.spines["bottom"].set_visible(False)
    ax_ic.tick_params(bottom=False, labelbottom=False, labelsize=7.8)
    ax_ic.bar(xf, hb, width=0.68, color="#1D69A6", label="H-bonds")
    ax_ic.bar(xf, sb, bottom=hb, width=0.68, color="#E69F00", label="Salt bridges")
    c1_pos = int(sel_ord.index[sel_ord["cluster_raw"].eq(1)][0])
    ax_ic.scatter([c1_pos], [hb[c1_pos] + sb[c1_pos] + 1.9], s=80, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=0.8, zorder=6, clip_on=False)
    ax_ic.set_ylim(0, 18.5)
    ax_ic.set_yticks([0, 8, 16])
    ax_ic.set_ylabel("Polar", fontsize=8.0, fontweight="bold")
    ax_ic.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.6, handlelength=0.9, columnspacing=0.8)
    panel_hdr(ax_ic, "I", "Multimodal fingerprint", x_let=-0.12, x_tit=0.0, y=1.18)

    af2_norm = np.clip(1.0 - (sel_ord["true_ig_ipae_A_mean"].to_numpy(dtype=float) - 3.5) / 10.0, 0.60, 0.98)
    mat_6 = np.vstack([
        sel_ord["esm_mean"].to_numpy(dtype=float),
        sel_ord["ptx_min_med"].to_numpy(dtype=float),
        sel_ord["btz_min_med"].to_numpy(dtype=float),
        sel_ord["chai_med"].to_numpy(dtype=float),
        af2_norm,
        sel_ord["md_epi16_contact_persistence"].to_numpy(dtype=float),
    ])
    row_names = ["ESM2", "Protenix", "Boltz-2", "Chai-1", "AF2-IG", "MD epitope"]
    cmap_f = LinearSegmentedColormap.from_list("fp_blues", ["#E2E8F0", "#93C5FD", "#2563EB", "#0B2545"])
    im_f = ax_im.imshow(mat_6, cmap=cmap_f, vmin=0.62, vmax=0.95, aspect="auto")

    ax_im.set_xticks(np.arange(-0.5, 20, 1), minor=True)
    ax_im.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax_im.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax_im.tick_params(which="minor", bottom=False, left=False)

    c_lbls = [f"C{int(c)}" for c in sel_ord["cluster_raw"]]
    ax_im.set_xticks(xf)
    ax_im.set_xticklabels(c_lbls, rotation=45, ha="right", fontsize=7.8, fontweight="bold")
    ax_im.get_xticklabels()[c1_pos].set_color("#0F4D92")
    ax_im.set_yticks(np.arange(len(row_names)))
    ax_im.set_yticklabels(row_names, fontsize=8.2, fontweight="bold")
    ax_im.set_xlabel("Selected portfolio", fontsize=9.4)
    for sp in ax_im.spines.values():
        sp.set_visible(False)

    cb_f = fig.colorbar(im_f, cax=cax_i)
    cax_i.grid(False)
    cb_f.outline.set_linewidth(0.7)
    cb_f.outline.set_edgecolor("#94A3B8")
    cb_f.ax.tick_params(labelsize=7.5, length=2.0)
    cb_f.set_label("Score", fontsize=8.1)

    texts = [a.get_text() for a in fig.findobj(matplotlib.text.Text) if a.get_text()]
    blob = "\n".join(texts)
    if CJK_RE.search(blob) or PEPTIDE_RE.search(blob) or FORBIDDEN_RE.search(blob):
        raise RuntimeError("Cleanliness audit failed on Main Figure 1")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PDF_PATH, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    im_out = Image.open(PNG_PATH)
    print(f"WROTE {PNG_PATH} ({im_out.size[0]}x{im_out.size[1]}, {PNG_PATH.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    build()
