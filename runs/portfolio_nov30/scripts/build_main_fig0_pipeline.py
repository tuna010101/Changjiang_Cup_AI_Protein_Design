#!/usr/bin/env python3
"""Main Figure 1: Tall Portrait (11.6 x 18.4 in) GitHub-Optimized Asymmetric 7-Panel Mosaic.

Designed specifically for crisp, spacious GitHub README vertical browsing:
- Tall portrait aspect ratio (H / W = 1.59) with 4 asymmetric vertical tiers
- 100% transparent RGBA 3D protein renders (zero opaque white background boxes)
- Preserves & enlarges the 4-stage 3D design pipeline flowchart (Panel A, 2x2 serpentine)
- Zero elementary line-chart filler; deliberately varied subpanel sizes across tiers:
    Tier 1 (100% width, tall hero flowchart):
      A: 2x2 serpentine 4-stage ray-traced 3D design & selection workflow diagram
    Tier 2 (Asymmetric 58% : 42%):
      B: Three-stratum Bezier alluvial flow (6 generative origins -> fold classes -> MILP 20)
      C: Five-predictor polar radar pentagon fingerprint (20-lead IQR, C42, Lead C1)
    Tier 3 (Reversed asymmetric 46% : 54%):
      D: Paired two-axis orthogonal predictor shift from conservative shell redesign
      E: Multi-tier 10 ns explicit-solvent MD raincloud distribution + transparent 3D fold
    Tier 4 (Asymmetric 60% : 40%):
      F: 20-lead x 6-track multimodal biophysical fingerprint matrix + polar contact crown
      G: Bivariate KDE iso-density contour & marginal ridge landscape of MD persistence
"""

from __future__ import annotations

import os
import re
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, PathPatch, Polygon, Rectangle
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
TRIAGE_TSV = PORT / "outsider_triage.tsv"
FUNNEL_TSV = PORT / "funnel_report.tsv"
MD_SUM_CSV = PORT / "p1_md_openmm/md_summary.csv"

OUT_DIR = ROOT / "docs/figures"
PNG_PATH = OUT_DIR / "main_fig0_pipeline_architecture.png"
PDF_PATH = OUT_DIR / "main_fig0_pipeline_architecture.pdf"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{15,}")
FORBIDDEN_RE = re.compile(
    r"(?i)\b(5090|grok|astra|codex|cursor|venusg|netsolp|matwings|asterfire|subagent|gpu)\b"
)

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


def map_family(route: str, origin: str) -> str:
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


def load_refinement_pairs() -> list[dict]:
    v4 = pd.read_csv(V4_CSV)
    triage = pd.read_csv(TRIAGE_TSV, sep="\t")
    specs = [
        ("Lead C1", "boltz2_core_L96_b011_r0", "boltz2_core_L96_b011_r0__mpnn_surf_6"),
        ("C2", "boltz2_core_L80_b002_r0", "boltz2_core_L80_b002_r0__ng_14"),
        ("C44", "boltz2_core_L96_b007_r0", "boltz2_core_L96_b007_r0__mpnn_surf_2"),
        ("C47", "run_0_il7ra_core_L90_chunk2_sample_50_seq0_seq0_sample_0", "il7ra_core_L90_rank_5__mpnn_surf_8"),
        ("C16", "run_0_il7ra_b3_core_L68_chunk3_sample_33_seq0_seq0_sample_0", "t3c016__r2step_2"),
        ("C10", "il7ra_wide_L70_rank_16", "il7ra_wide_L70_rank_16__N41T"),
    ]
    rows = []
    for label, par_id, chd_id in specs:
        rp = v4[v4["design_id"] == par_id].iloc[0]
        p_orth = min(float(rp["v4_ptx_min"]), float(rp["v4_btz_min"]))
        p_chai = float(rp["v4_chai1_iptm_final"])
        rc_df = v4[v4["design_id"] == chd_id]
        if len(rc_df):
            rc = rc_df.iloc[0]
            c_orth = min(float(rc["v4_ptx_min"]), float(rc["v4_btz_min"]))
            c_chai = float(rc["v4_chai1_iptm_final"])
        else:
            rt = triage[triage["design_id"] == chd_id].iloc[0]
            c_orth = min(float(rt["ptx_min"]), float(rt["btz_min"]))
            c_chai = float(rt["chai1_iptm"])
        rows.append(
            {
                "label": label,
                "is_lead": label == "Lead C1",
                "p_orth": p_orth,
                "c_orth": c_orth,
                "p_chai": p_chai,
                "c_chai": c_chai,
            }
        )
    return rows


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
    """Panel A: 2x2 Serpentine 4-Stage 3D Structural Pipeline Flowchart (Transparent RGBA!).

    Stage 1 (Top-Left)  --->  Stage 2 (Top-Right)
                                      |
                                      v (393 -> 84 4-model consensus)
    Stage 4 (Bot-Left)  <---  Stage 3 (Bot-Right)   [or Z-flow 1->2, then 3->4 left-to-right!]
    Using clean Z-flow (1 -> 2 on top deck, curved S-connector to 3 -> 4 on bottom deck)
    so left-to-right reading order (1, 2, then 3, 4) is 100% natural!
    """
    ax = fig.add_subplot(gs_slot)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    fx_w = [pe.withStroke(linewidth=2.8, foreground="white")]

    ax.text(
        -0.032, 1.015, "A",
        transform=ax.transAxes, fontsize=17.0, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )
    ax.text(
        0.002, 1.015, "Four-stage cysteine-free miniprotein generation, core-locked redesign & biophysical selection workflow",
        transform=ax.transAxes, fontsize=11.8, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )

    # Subtle tinted backdrop zones (demonstrating 100% transparent RGBA proteins with zero white boxes!)
    zones = [
        (0.000, 0.530, 0.455, 0.445, "#F8FAFC", "#0F4D92", "1", "Multi-paradigm 0-Cys generation",
         "IL-7Rα D1–D2 cleft · 6 generative paradigms", "V58 / L80 / Y139 triad · ≥ 8.0 Å glycan-clear (n = 3,513)"),
        (0.545, 0.530, 0.455, 0.445, "#F8FAFC", "#1D69A6", "2", "Core-locked (< 8.0 Å) shell redesign",
         "Freeze interface core · Scrub ≥ 8.0 Å solvent shell", "Eliminates NG/NS deamidation & NxS/T sequons"),
        (0.000, 0.015, 0.455, 0.445, "#F8FAFC", "#009E73", "3", "5-predictor, OpenMM MD & 9XEA gate",
         "AF2-IG (50/53) + 10 ns explicit-solvent MD + TM dimer", "< 2.0 Å rigid fold · +55.4 Å above lipid outer leaflet"),
        (0.545, 0.015, 0.455, 0.445, "#F8FAFC", "#6D28D9", "4", "0–1 MILP diverse 0-Cys portfolio",
         "Pairwise SeqID < 50% · Published binder ID ≤ 70%", "20 non-redundant leads covering all 6 families"),
    ]

    for x0, y0, w, h, bg_c, bar_c, num, tit, sub, foot in zones:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), w, h,
                boxstyle="round,pad=0.0,rounding_size=0.018",
                facecolor=bg_c, edgecolor="#E2E8F0", linewidth=0.9, zorder=1,
            )
        )
        ax.plot([x0 + 0.018, x0 + w - 0.018], [y0 + h - 0.004, y0 + h - 0.004], color=bar_c, lw=3.0, solid_capstyle="round", zorder=3)
        ax.text(x0 + 0.022, y0 + h - 0.030, f"{num}   {tit}", fontsize=10.6, fontweight="bold", color=bar_c, ha="left", va="top", zorder=4)
        ax.text(x0 + 0.022, y0 + h - 0.078, sub, fontsize=8.5, color="#475569", ha="left", va="top", zorder=4)
        ax.text(x0 + 0.022, y0 + 0.018, foot, fontsize=8.3, fontweight="bold", color="#334155", ha="left", va="bottom", zorder=4)

    # Flow Arrow 1 -> 2 (Top deck)
    ax.add_patch(
        FancyArrowPatch(
            (0.462, 0.745), (0.538, 0.745),
            arrowstyle="-|>,head_length=0.35,head_width=0.22",
            mutation_scale=13.0, lw=2.0, color="#0F4D92", zorder=6,
        )
    )
    ax.text(0.500, 0.782, "3,513 → 393", fontsize=8.8, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")
    ax.text(0.500, 0.708, "clean 0-Cys", fontsize=8.0, color="#64748B", ha="center", va="top")

    # Smooth Z-flow connector 2 -> 3 (from bottom of Stage 2 across midline to top of Stage 3)
    z_verts = [
        (0.772, 0.524),
        (0.772, 0.492),
        (0.228, 0.498),
        (0.228, 0.466),
    ]
    ax.plot([0.772, 0.772], [0.526, 0.496], color="#1D69A6", lw=1.8, zorder=5)
    ax.plot([0.772, 0.228], [0.496, 0.496], color="#1D69A6", lw=1.8, ls=(0, (4.0, 2.0)), zorder=5)
    ax.add_patch(
        FancyArrowPatch(
            (0.228, 0.498), (0.228, 0.463),
            arrowstyle="-|>,head_length=0.32,head_width=0.20",
            mutation_scale=12.0, lw=1.8, color="#009E73", zorder=6,
        )
    )
    t_mid = ax.text(
        0.500, 0.496, "4-model consensus gate:  393 → 84 designs (53 clean clusters)",
        fontsize=8.4, fontweight="bold", color="#0F4D92", ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.24,rounding_size=0.3", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.9},
        zorder=7,
    )

    # Flow Arrow 3 -> 4 (Bottom deck)
    ax.add_patch(
        FancyArrowPatch(
            (0.462, 0.235), (0.538, 0.235),
            arrowstyle="-|>,head_length=0.35,head_width=0.22",
            mutation_scale=13.0, lw=2.0, color="#009E73", zorder=6,
        )
    )
    ax.text(0.500, 0.272, "53 → 20", fontsize=9.0, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")
    ax.text(0.500, 0.198, "0–1 MILP", fontsize=8.0, color="#64748B", ha="center", va="top")

    # Stage 1 3D transparent RGBA render
    ins1 = ax.inset_axes([0.020, 0.575, 0.415, 0.295], zorder=4)
    ins1.patch.set_alpha(0.0)
    ins1.set_axis_off()
    img1 = load_protein_rgba(V2_ASSETS / "fig1_stage1_ensemble.png", pad=6)
    ins1.imshow(img1, interpolation="lanczos")
    h1, w1 = img1.shape[:2]
    ins1.set_xlim(-w1 * 0.40, w1 * 1.56)
    ins1.set_ylim(h1 * 1.02, -h1 * 0.02)
    tg1 = ins1.text(-w1 * 0.38, h1 * 0.24, "IL-7Rα D1–D2\n(WT Ile66)", fontsize=8.3, fontweight="bold", color="#334155", ha="left", va="center")
    tg1.set_path_effects(fx_w)
    ins1.plot([w1 * 0.12, w1 * 0.38], [h1 * 0.24, h1 * 0.24], color="#64748B", lw=1.05)
    tg2 = ins1.text(-w1 * 0.38, h1 * 0.58, "N29 / N131\nN-glycans", fontsize=8.3, fontweight="bold", color="#6A3D9A", ha="left", va="center")
    tg2.set_path_effects(fx_w)
    ins1.plot([w1 * 0.10, w1 * 0.41], [h1 * 0.58, h1 * 0.58], color="#6A3D9A", lw=1.05)
    tg3 = ins1.text(w1 * 1.54, h1 * 0.68, "0-Cys de novo\nscaffolds", fontsize=8.3, fontweight="bold", color="#0F4D92", ha="right", va="center")
    tg3.set_path_effects(fx_w)
    ins1.plot([w1 * 0.94, w1 * 1.05], [h1 * 0.68, h1 * 0.68], color="#0F4D92", lw=1.05)

    # Stage 2 3D transparent RGBA render
    ins2 = ax.inset_axes([0.565, 0.575, 0.415, 0.295], zorder=4)
    ins2.patch.set_alpha(0.0)
    ins2.set_axis_off()
    img2 = load_protein_rgba(V2_ASSETS / "fig1_stage2_shell.png", pad=6)
    ins2.imshow(img2, interpolation="lanczos")
    h2, w2 = img2.shape[:2]
    ins2.set_xlim(-w2 * 0.30, w2 * 1.34)
    ins2.set_ylim(h2 * 1.02, -h2 * 0.02)
    tc1 = ins2.text(-w2 * 0.28, h2 * 0.78, "Frozen core\n(< 8.0 Å, navy)", fontsize=8.4, fontweight="bold", color="#0F4D92", ha="left", va="center")
    tc1.set_path_effects(fx_w)
    ins2.plot([w2 * 0.16, w2 * 0.48], [h2 * 0.78, h2 * 0.72], color="#0F4D92", lw=1.1)
    tc2 = ins2.text(w2 * 1.32, h2 * 0.22, "Edited shell\n(≥ 8.0 Å, gold)", fontsize=8.4, fontweight="bold", color="#B45309", ha="right", va="center")
    tc2.set_path_effects(fx_w)
    ins2.plot([w2 * 0.88, w2 * 0.74], [h2 * 0.22, h2 * 0.22], color="#D97706", lw=1.1)

    # Stage 3 3D transparent RGBA render: 9XEA membrane homodimer over lipid bilayer slab
    ins3 = ax.inset_axes([0.020, 0.058, 0.415, 0.298], zorder=4)
    ins3.patch.set_alpha(0.0)
    ins3.set_axis_off()
    mem_rgba = load_protein_rgba(REND / "panel_membrane.png", pad=6)
    hm, wm = mem_rgba.shape[:2]
    y_leaf = hm * 0.76
    # Draw bilayer UNDER the transparent RGBA protein!
    ins3.add_patch(Rectangle((-wm * 0.36, y_leaf), wm * 1.72, hm * 0.18, facecolor="#F5E8D3", edgecolor="none", alpha=0.72, zorder=1))
    ins3.plot([-wm * 0.36, wm * 1.36], [y_leaf, y_leaf], color="#9A7240", lw=1.35, ls=(0, (3.2, 1.6)), zorder=2)
    ins3.imshow(mem_rgba, interpolation="lanczos", zorder=3)
    ins3.set_xlim(-wm * 0.88, wm * 1.68)
    ins3.set_ylim(hm * 1.03, -hm * 0.03)
    tm1 = ins3.text(-wm * 0.85, hm * 0.22, "Bound Lead C1\n(2:2 ectodomain)", fontsize=8.1, fontweight="bold", color="#0F4D92", ha="left", va="center", zorder=5)
    tm1.set_path_effects(fx_w)
    tm2 = ins3.text(-wm * 0.85, hm * 0.84, "9XEA TM dimer\nin lipid bilayer", fontsize=8.0, fontweight="bold", color="#855E31", ha="left", va="center", zorder=5)
    tm2.set_path_effects(fx_w)
    ins3.add_patch(
        FancyArrowPatch(
            (wm * 1.08, y_leaf), (wm * 1.08, hm * 0.36),
            arrowstyle="<->", mutation_scale=9.5, lw=1.35, color="#0F4D92", zorder=5,
        )
    )
    tm3 = ins3.text(wm * 1.14, hm * 0.56, "+55.4 Å\nclearance", fontsize=8.3, fontweight="bold", color="#0F4D92", ha="left", va="center", zorder=5)
    tm3.set_path_effects(fx_w)

    # Stage 4 3D transparent RGBA showcase: 4 diverse bound complexes
    quad = [
        ("cpx_C1.png", "Lead C1 (96 aa)", "#0F4D92", 0.562, 0.205),
        ("cpx_C42.png", "C42 (92 aa)", "#047857", 0.775, 0.205),
        ("cpx_C26.png", "C26 (75 aa)", "#6D28D9", 0.562, 0.056),
        ("cpx_C2.png", "C2 (80 aa)", "#B45309", 0.775, 0.056),
    ]
    for fn, lbl, col_q, qx, qy in quad:
        insq = ax.inset_axes([qx, qy + 0.024, 0.195, 0.125], zorder=4)
        insq.patch.set_alpha(0.0)
        insq.set_axis_off()
        insq.imshow(load_protein_rgba(V2_ASSETS / fn, pad=4), interpolation="lanczos")
        tq = ax.text(qx + 0.098, qy + 0.004, lbl, fontsize=8.1, fontweight="bold", color=col_q, ha="center", va="bottom", zorder=5)
        tq.set_path_effects(fx_w)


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

    # Tall portrait GitHub-optimized figure (11.6 x 18.4 in)
    fig = plt.figure(figsize=(11.6, 18.4), dpi=300, facecolor="white")
    gs_outer = fig.add_gridspec(
        4, 1,
        height_ratios=[1.62, 1.00, 0.96, 1.06],
        left=0.068, right=0.975, top=0.968, bottom=0.038,
        hspace=0.27,
    )

    # ==================================================================
    # Tier 1 (100% width): 2x2 Serpentine 4-Stage 3D Pipeline Flowchart (A)
    # ==================================================================
    draw_serpentine_flowchart(fig, gs_outer[0])

    # ==================================================================
    # Tier 2 (Asymmetric 58% : 42%): Alluvial Flow (B) + 5-Predictor Radar (C)
    # ==================================================================
    gs_t2 = gs_outer[1].subgridspec(1, 2, width_ratios=[1.38, 1.00], wspace=0.24)

    # --- Panel B: 3-Stratum Bezier Alluvial Flow ---
    ax_b = fig.add_subplot(gs_t2[0, 0])
    ax_b.set_xlim(-0.34, 2.38)
    ax_b.set_ylim(-0.03, 1.05)
    ax_b.set_axis_off()
    panel_hdr(ax_b, "B", "Generative-to-MILP portfolio alluvial flow (n = 53)", x_let=-0.06, x_tit=0.01, y=1.05)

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
        pos = {}
        y_cur = 0.955
        for k, cnt in zip(items, counts):
            h = max(0.018, avail * (cnt / tot))
            pos[k] = (y_cur - h, y_cur, cnt)
            y_cur = y_cur - h - gap
        return pos

    pos_fam = layout_nodes(FAM_ORDER, "family", gap=0.022)
    pos_len = layout_nodes(fclasses, "fclass", gap=0.045)
    pos_out = layout_nodes(outcomes, "out_lbl", gap=0.065)

    bw = 0.088
    x_s0, x_s1, x_s2 = 0.24, 1.08, 1.90

    for k in FAM_ORDER:
        yb, yt, cnt = pos_fam[k]
        ax_b.add_patch(Rectangle((x_s0 - bw / 2, yb), bw, yt - yb, facecolor=FAM_COLORS[k], edgecolor="white", lw=0.7, zorder=4))
        short_k = k.replace("Surface redesign", "Surf. redesign").replace("Mosaic-", "Mos-")
        ax_b.text(x_s0 - bw / 2 - 0.03, 0.5 * (yb + yt), f"{short_k} ({cnt})", fontsize=8.3, fontweight="bold", color=F4P["ink"], ha="right", va="center")

    for k in fclasses:
        yb, yt, cnt = pos_len[k]
        ax_b.add_patch(Rectangle((x_s1 - bw / 2, yb), bw, yt - yb, facecolor=fclass_cols[k], edgecolor="white", lw=0.7, zorder=4))
        lbl_mid = k.split(" ")[0] + "\n" + k.split(" ", 1)[1]
        tm = ax_b.text(x_s1, 0.5 * (yb + yt), f"{lbl_mid}\n(n={cnt})", fontsize=7.9, fontweight="bold", color=F4P["ink"], ha="center", va="center", zorder=6)
        tm.set_path_effects(fx_w)

    for k in outcomes:
        yb, yt, cnt = pos_out[k]
        ax_b.add_patch(Rectangle((x_s2 - bw / 2, yb), bw, yt - yb, facecolor=out_cols[k], edgecolor="#64748B" if "33" in k else "#0B2545", lw=0.8, zorder=4))
        lbl_r = "Selected\n20 leads\n(6/6 fam.)" if "20" in k else "Pruned\n33 clones\n(≥50% ID)"
        ax_b.text(x_s2 + bw / 2 + 0.03, 0.5 * (yb + yt), lbl_r, fontsize=8.4, fontweight="bold", color="#0F4D92" if "20" in k else "#64748B", ha="left", va="center")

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
            draw_sankey_ribbon(ax_b, x_s0 + bw / 2, cur_f[fk] - dh0, cur_f[fk], x_s1 - bw / 2, cur_l_in[lk] - dh1, cur_l_in[lk], FAM_COLORS[fk], alpha=0.38, z=2)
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
            draw_sankey_ribbon(ax_b, x_s1 + bw / 2, cur_l_out[lk] - dh0, cur_l_out[lk], x_s2 - bw / 2, cur_o_in[ok] - dh1, cur_o_in[ok], col_rib, alpha=alp_rib, z=3 if "20" in ok else 1)
            cur_l_out[lk] -= dh0
            cur_o_in[ok] -= dh1

    for xv, hdr_txt in ((x_s0, "Generative origin"), (x_s1, "Scaffold class"), (x_s2, "MILP decision")):
        ax_b.text(xv, 0.99, hdr_txt, fontsize=8.4, fontweight="bold", color="#475569", ha="center", va="bottom")

    # --- Panel C: 5-Predictor Polar Radar Pentagon Fingerprint ---
    ax_c = fig.add_subplot(gs_t2[0, 1])
    ax_c.set_aspect("equal")
    ax_c.set_xlim(-1.42, 1.42)
    ax_c.set_ylim(-1.30, 1.30)
    ax_c.set_axis_off()
    panel_hdr(ax_c, "C", "5-predictor consensus radar", x_let=-0.08, x_tit=0.04, y=1.05)

    pred_cols = ["esm_mean", "ptx_min_med", "btz_min_med", "chai_med", "true_ig_binder_plddt_mean"]
    pred_lbls = ["ESM2\nipSAE", "Protenix\nipSAE", "Boltz-2\nipSAE", "Chai-1\nipTM", "AF2-IG\npLDDT"]
    angles = np.linspace(0.5 * np.pi, 0.5 * np.pi - 2.0 * np.pi, len(pred_cols), endpoint=False)
    r_min, r_max = 0.55, 0.98

    def to_xy(vals: np.ndarray) -> np.ndarray:
        rr = np.clip((vals - r_min) / (r_max - r_min), 0.06, 1.0)
        return np.column_stack([rr * np.cos(angles), rr * np.sin(angles)])

    for lv in (0.65, 0.75, 0.85, 0.95):
        pts_ring = to_xy(np.full(len(pred_cols), lv))
        ax_c.add_patch(Polygon(pts_ring, closed=True, fill=False, edgecolor="#CBD5E1", lw=0.8, ls="--" if lv == 0.75 else "-", zorder=1))
        ax_c.text(0.03, (lv - r_min) / (r_max - r_min) + 0.02, f"{lv:.2f}", fontsize=7.4, color="#64748B", ha="left", va="bottom")

    for ang, lbl in zip(angles, pred_lbls):
        ax_c.plot([0, np.cos(ang)], [0, np.sin(ang)], color="#CBD5E1", lw=0.85, zorder=1)
        ax_c.text(1.23 * np.cos(ang), 1.20 * np.sin(ang), lbl, fontsize=8.4, fontweight="bold", color=F4P["ink"], ha="center", va="center")

    mat_p = sel_df[pred_cols].to_numpy(dtype=float)
    q25_p, q50_p, q75_p = np.percentile(mat_p, [25, 50, 75], axis=0)
    p_outer = to_xy(q75_p)
    p_inner = to_xy(q25_p)[::-1]
    ring_verts = np.vstack([p_outer, p_outer[:1], p_inner, p_inner[:1]])
    ring_codes = [MplPath.MOVETO] + [MplPath.LINETO] * len(p_outer) + [MplPath.MOVETO] + [MplPath.LINETO] * len(p_inner)
    ax_c.add_patch(PathPatch(MplPath(ring_verts, ring_codes), facecolor="#93C5FD", edgecolor="none", alpha=0.36, zorder=2))
    ax_c.add_patch(Polygon(to_xy(q50_p), closed=True, fill=False, edgecolor="#3B82F6", lw=1.3, ls="--", zorder=3))

    c42_p = sel_df.loc[sel_df["cluster_raw"].eq(42), pred_cols].iloc[0].to_numpy(dtype=float)
    c1_p = sel_df.loc[sel_df["cluster_raw"].eq(1), pred_cols].iloc[0].to_numpy(dtype=float)
    xy_c42, xy_c1 = to_xy(c42_p), to_xy(c1_p)
    ax_c.add_patch(Polygon(xy_c42, closed=True, facecolor="#009E73", alpha=0.10, edgecolor="none", zorder=3))
    ax_c.add_patch(Polygon(xy_c42, closed=True, fill=False, edgecolor="#009E73", lw=1.8, zorder=4))
    ax_c.scatter(xy_c42[:, 0], xy_c42[:, 1], s=26, color="#009E73", zorder=5)

    ax_c.add_patch(Polygon(xy_c1, closed=True, facecolor="#0F4D92", alpha=0.14, edgecolor="none", zorder=4))
    ax_c.add_patch(Polygon(xy_c1, closed=True, fill=False, edgecolor="#0F4D92", lw=2.2, zorder=5))
    ax_c.scatter(xy_c1[:, 0], xy_c1[:, 1], s=48, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=0.7, zorder=6)

    ax_c.legend(
        handles=[
            Line2D([0], [0], color="#0F4D92", marker="*", ms=7, lw=2.0, label="Lead C1"),
            Line2D([0], [0], color="#009E73", marker="o", ms=4.5, lw=1.7, label="C42"),
            Patch(facecolor="#93C5FD", alpha=0.45, edgecolor="#3B82F6", ls="--", label="20-lead IQR"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
        fontsize=7.8, columnspacing=0.7, handlelength=1.1, handletextpad=0.3,
    )

    # ==================================================================
    # Tier 3 (Reversed Asymmetric 46% : 54%): Orthogonal Gain (D) + MD Raincloud (E)
    # ==================================================================
    gs_t3 = gs_outer[2].subgridspec(1, 2, width_ratios=[0.88, 1.04], wspace=0.27)

    # --- Panel D: Paired Orthogonal Predictor Shift ---
    gs_d = gs_t3[0, 0].subgridspec(1, 2, wspace=0.14)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1], sharey=ax_d1)

    pairs = load_refinement_pairs()
    yd = np.arange(len(pairs))[::-1]
    ax_d1.axvspan(0.66, 0.75, color="#FFF1F2", alpha=0.75, zorder=0)
    ax_d2.axvspan(0.50, 0.60, color="#FFF1F2", alpha=0.75, zorder=0)
    ax_d1.axvline(0.75, color="#94A3B8", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    ax_d2.axvline(0.60, color="#94A3B8", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    ax_d1.text(0.745, -0.34, "0.75", fontsize=7.9, fontweight="bold", color="#9F1239", ha="right", va="bottom")
    ax_d2.text(0.594, -0.34, "0.60", fontsize=7.9, fontweight="bold", color="#9F1239", ha="right", va="bottom")

    for y, r in zip(yd, pairs):
        col = "#0F4D92" if r["is_lead"] else "#009E73"
        for ax_cur, pv, cv in ((ax_d1, r["p_orth"], r["c_orth"]), (ax_d2, r["p_chai"], r["c_chai"])):
            ax_cur.plot([pv, cv], [y, y], color="#94A3B8", lw=1.35, zorder=2)
            if abs(cv - pv) >= 0.015:
                ax_cur.add_patch(
                    FancyArrowPatch(
                        (pv, y), (cv, y),
                        arrowstyle="-|>,head_length=0.25,head_width=0.14",
                        mutation_scale=8.5, lw=1.45, color=col, shrinkA=3.5, shrinkB=4.0, zorder=3,
                    )
                )
            ax_cur.scatter([pv], [y], s=38, facecolor="white", edgecolor="#64748B", linewidth=1.2, zorder=4)
            ax_cur.scatter(
                [cv], [y],
                s=115 if r["is_lead"] else 44,
                marker="*" if r["is_lead"] else "o",
                facecolor=col, edgecolor="#E69F00" if r["is_lead"] else F4P["ink"],
                linewidth=0.9 if r["is_lead"] else 0.6, zorder=5,
            )

    ax_d1.set_yticks(yd)
    ax_d1.set_yticklabels([r["label"] for r in pairs], fontsize=9.0, fontweight="bold")
    ax_d1.get_yticklabels()[0].set_color("#0F4D92")
    ax_d1.set_xlim(0.68, 0.88)
    ax_d1.set_ylim(-0.46, len(pairs) - 0.5)
    ax_d1.set_xticks([0.70, 0.78, 0.86])
    ax_d1.set_xlabel("Orthogonal ipSAE", fontsize=9.5)
    despine(ax_d1, grid=False)

    ax_d2.set_xlim(0.53, 0.85)
    ax_d2.set_xticks([0.60, 0.70, 0.80])
    ax_d2.set_xlabel("Chai-1 ipTM", fontsize=9.5)
    ax_d2.tick_params(labelleft=False)
    despine(ax_d2, grid=False)
    ax_d2.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#64748B", markeredgewidth=1.2, markersize=5.4, label="Before"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#009E73", markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=5.6, label="After"),
        ],
        loc="lower right", frameon=False, fontsize=8.0, handletextpad=0.25,
    )
    panel_hdr(ax_d1, "D", "Conservative shell redesign gain", x_let=-0.34, x_tit=0.0, y=1.055)

    # --- Panel E: 10 ns Explicit-Solvent MD Raincloud + Transparent 3D Monomer Fold ---
    ax_e = fig.add_subplot(gs_t3[0, 1])
    despine(ax_e, grid=True)
    ax_e.yaxis.grid(False)
    ax_e.axvspan(0.35, 2.00, color="#F0FDF4", alpha=0.68, zorder=0)
    ax_e.axvline(2.00, color="#047857", lw=1.1, ls=(0, (3.0, 1.6)), zorder=2)
    ax_e.text(1.97, 2.45, "< 2.0 Å rigid-fold gate", fontsize=8.2, fontweight="bold", color="#047857", ha="right", va="bottom")

    tiers = [
        ("Last-2 ns\nfold RMSD", "md_binder_rmsd_last2ns_A", "#3B82F6"),
        ("10 ns mean\nfold RMSD", "md_binder_rmsd_mean_A", "#1D4ED8"),
        ("Internal core\nCα RMSD", "md_binder_internal_rmsd_A", "#0F4D92"),
    ]
    rng_e = np.random.default_rng(42)
    xg = np.linspace(0.40, 2.25, 160)
    for yi, (tlbl, col_m, col_v) in enumerate(tiers):
        vals = sel_df[col_m].to_numpy(dtype=float)
        kde = gaussian_kde(vals, bw_method=0.42)
        dens = kde(xg)
        dens = 0.40 * dens / max(dens.max(), 1e-6)
        ax_e.fill_between(xg, yi + 0.04, yi + 0.04 + dens, color=col_v, alpha=0.28, lw=1.15, edgecolor=col_v, zorder=3)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_e.plot([q25, q75], [yi - 0.03, yi - 0.03], color=col_v, lw=3.2, solid_capstyle="round", zorder=4)
        ax_e.scatter([q50], [yi - 0.03], s=28, facecolor="white", edgecolor=col_v, lw=1.3, zorder=5)
        jit = rng_e.uniform(-0.22, -0.09, size=len(vals))
        ax_e.scatter(vals, np.full(len(vals), yi) + jit, s=22, facecolor=col_v, alpha=0.68, edgecolor="white", lw=0.4, zorder=4)

        v_c1 = float(sel_df.loc[sel_df["cluster_raw"].eq(1), col_m].iloc[0])
        v_c42 = float(sel_df.loc[sel_df["cluster_raw"].eq(42), col_m].iloc[0])
        ax_e.scatter([v_c1], [yi + 0.04], s=100, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=0.9, zorder=6)
        ax_e.scatter([v_c42], [yi + 0.04], s=34, marker="o", facecolor="#009E73", edgecolor="white", lw=0.7, zorder=6)

    # Embed 100% transparent RGBA 3D fold of Lead C1 floating seamlessly inside the green zone!
    ins_c1 = ax_e.inset_axes([0.65, 0.44, 0.22, 0.44], zorder=5)
    ins_c1.patch.set_alpha(0.0)
    ins_c1.set_axis_off()
    ins_c1.imshow(load_protein_rgba(THUMBS / "C1.png", pad=4), interpolation="lanczos")
    t_c1f = ax_e.text(0.76, 0.40, "Lead C1\n(0.99 Å)", transform=ax_e.transAxes, fontsize=7.9, fontweight="bold", color="#0F4D92", ha="center", va="top", zorder=6)
    t_c1f.set_path_effects(fx_w)

    ax_e.set_yticks([0, 1, 2])
    ax_e.set_yticklabels([t[0] for t in tiers], fontsize=8.6, fontweight="bold")
    ax_e.set_xlim(0.42, 2.28)
    ax_e.set_ylim(-0.36, 2.62)
    ax_e.set_xlabel("10 ns explicit-solvent RMSD (Å, 20 leads × 500 frames)", fontsize=9.5)
    panel_hdr(ax_e, "E", "Explicit-solvent MD raincloud stability", x_let=-0.20, x_tit=0.0, y=1.055)

    # ==================================================================
    # Tier 4 (Asymmetric 60% : 40%): 20-Lead Fingerprint Matrix (F) + KDE Landscape (G)
    # ==================================================================
    gs_t4 = gs_outer[3].subgridspec(1, 2, width_ratios=[1.45, 1.00], wspace=0.25)

    # --- Panel F: 20-Lead x 6-Track Biophysical Fingerprint Matrix + Polar Crown ---
    gs_f = gs_t4[0, 0].subgridspec(2, 2, height_ratios=[0.33, 0.67], width_ratios=[1.0, 0.030], hspace=0.06, wspace=0.035)
    ax_fc = fig.add_subplot(gs_f[0, 0])
    ax_fm = fig.add_subplot(gs_f[1, 0], sharex=ax_fc)
    cax_f = fig.add_subplot(gs_f[1, 1])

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

    despine(ax_fc, grid=False)
    ax_fc.spines["bottom"].set_visible(False)
    ax_fc.tick_params(bottom=False, labelbottom=False, labelsize=7.8)
    ax_fc.bar(xf, hb, width=0.68, color="#1D69A6", label="H-bonds")
    ax_fc.bar(xf, sb, bottom=hb, width=0.68, color="#E69F00", label="Salt bridges")
    c1_pos = int(sel_ord.index[sel_ord["cluster_raw"].eq(1)][0])
    ax_fc.scatter([c1_pos], [hb[c1_pos] + sb[c1_pos] + 1.9], s=80, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=0.8, zorder=6, clip_on=False)
    ax_fc.set_ylim(0, 18.5)
    ax_fc.set_yticks([0, 8, 16])
    ax_fc.set_ylabel("Polar\ncontacts", fontsize=8.0, fontweight="bold")
    ax_fc.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.7, handlelength=0.9, columnspacing=0.8)
    panel_hdr(ax_fc, "F", "20-lead multimodal consensus & polar network", x_let=-0.12, x_tit=0.0, y=1.18)

    af2_norm = np.clip(1.0 - (sel_ord["true_ig_ipae_A_mean"].to_numpy(dtype=float) - 3.5) / 10.0, 0.60, 0.98)
    mat_6 = np.vstack([
        sel_ord["esm_mean"].to_numpy(dtype=float),
        sel_ord["ptx_min_med"].to_numpy(dtype=float),
        sel_ord["btz_min_med"].to_numpy(dtype=float),
        sel_ord["chai_med"].to_numpy(dtype=float),
        af2_norm,
        sel_ord["md_epi16_contact_persistence"].to_numpy(dtype=float),
    ])
    row_names = ["ESM2 ipSAE", "Protenix", "Boltz-2", "Chai-1 ipTM", "AF2-IG pose", "MD epitope"]
    cmap_f = LinearSegmentedColormap.from_list("fp_blues", ["#E2E8F0", "#93C5FD", "#2563EB", "#0B2545"])
    im_f = ax_fm.imshow(mat_6, cmap=cmap_f, vmin=0.62, vmax=0.95, aspect="auto")

    ax_fm.set_xticks(np.arange(-0.5, 20, 1), minor=True)
    ax_fm.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax_fm.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax_fm.tick_params(which="minor", bottom=False, left=False)

    c_lbls = [f"C{int(c)}" for c in sel_ord["cluster_raw"]]
    ax_fm.set_xticks(xf)
    ax_fm.set_xticklabels(c_lbls, rotation=45, ha="right", fontsize=7.9, fontweight="bold")
    ax_fm.get_xticklabels()[c1_pos].set_color("#0F4D92")
    ax_fm.set_yticks(np.arange(len(row_names)))
    ax_fm.set_yticklabels(row_names, fontsize=8.3, fontweight="bold")
    ax_fm.set_xlabel("Selected non-redundant 0-Cys portfolio (20 leads, < 50% seq ID)", fontsize=9.4)
    for sp in ax_fm.spines.values():
        sp.set_visible(False)

    cb_f = fig.colorbar(im_f, cax=cax_f)
    cax_f.grid(False)
    cb_f.outline.set_linewidth(0.7)
    cb_f.outline.set_edgecolor("#94A3B8")
    cb_f.ax.tick_params(labelsize=7.5, length=2.0)
    cb_f.set_label("Score", fontsize=8.1)

    # --- Panel G: Bivariate KDE Contour & Marginal Ridge Landscape ---
    gs_g = gs_t4[0, 1].subgridspec(2, 2, height_ratios=[0.20, 0.80], width_ratios=[0.82, 0.18], hspace=0.05, wspace=0.05)
    ax_gt = fig.add_subplot(gs_g[0, 0])
    ax_gm = fig.add_subplot(gs_g[1, 0], sharex=ax_gt)
    ax_gr = fig.add_subplot(gs_g[1, 1], sharey=ax_gm)

    pol_x = sel_df["md_hbond_mean"].to_numpy(dtype=float) + sel_df["md_saltbridge_mean"].to_numpy(dtype=float)
    epi_y = 100.0 * sel_df["md_epi16_contact_persistence"].to_numpy(dtype=float)
    ipae_c = sel_df["true_ig_ipae_A_mean"].to_numpy(dtype=float)

    gx_grid, gy_grid = np.mgrid[5.5:16.5:80j, 50.0:97.0:80j]
    kde2 = gaussian_kde(np.vstack([pol_x, epi_y]), bw_method=0.55)
    gz = kde2(np.vstack([gx_grid.ravel(), gy_grid.ravel()])).reshape(gx_grid.shape)
    ax_gm.contourf(gx_grid, gy_grid, gz, levels=5, cmap="Blues", alpha=0.30, zorder=1)
    ax_gm.contour(gx_grid, gy_grid, gz, levels=4, colors="#60A5FA", linewidths=0.75, alpha=0.65, zorder=2)

    despine(ax_gm, grid=True)
    cmap_g = LinearSegmentedColormap.from_list("ipae_g", ["#0B2545", "#1D4ED8", "#60A5FA", "#CBD5E1"])
    ax_gm.scatter(pol_x, epi_y, c=ipae_c, cmap=cmap_g, s=48, edgecolors=F4P["ink"], linewidths=0.6, zorder=4)

    for cid_k, lbl_k, (dx_k, dy_k), ha_k, col_k in (
        (1, "Lead C1", (-11, 2), "right", "#0F4D92"),
        (42, "C42", (9, -3), "left", "#047857"),
    ):
        rk = sel_df.loc[sel_df["cluster_raw"].eq(cid_k)].iloc[0]
        px_k = float(rk["md_hbond_mean"] + rk["md_saltbridge_mean"])
        py_k = 100.0 * float(rk["md_epi16_contact_persistence"])
        if cid_k == 1:
            ax_gm.scatter([px_k], [py_k], s=170, marker="*", facecolor="#0F4D92", edgecolor="#E69F00", lw=1.3, zorder=6)
        ann = ax_gm.annotate(
            lbl_k, xy=(px_k, py_k), xytext=(dx_k, dy_k), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color=col_k, ha=ha_k, va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.85, "color": "#64748B"}, zorder=7,
        )
        ann.set_path_effects(fx_w)

    ax_gm.set_xlim(5.6, 16.6)
    ax_gm.set_ylim(51.5, 96.5)
    ax_gm.set_xlabel("Mean H-bonds + salt bridges", fontsize=9.4)
    ax_gm.set_ylabel("MD epitope persistence (%)", fontsize=9.4)

    xx_t = np.linspace(5.6, 16.6, 120)
    dt = gaussian_kde(pol_x, bw_method=0.45)(xx_t)
    ax_gt.fill_between(xx_t, 0, dt, color="#2563EB", alpha=0.30)
    ax_gt.plot(xx_t, dt, color="#0F4D92", lw=1.2)
    ax_gt.set_axis_off()
    panel_hdr(ax_gt, "G", "MD polar–persistence landscape", x_let=-0.20, x_tit=0.0, y=1.25)

    yy_r = np.linspace(51.5, 96.5, 120)
    dr = gaussian_kde(epi_y, bw_method=0.45)(yy_r)
    ax_gr.fill_betweenx(yy_r, 0, dr, color="#009E73", alpha=0.28)
    ax_gr.plot(dr, yy_r, color="#047857", lw=1.2)
    ax_gr.set_axis_off()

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
