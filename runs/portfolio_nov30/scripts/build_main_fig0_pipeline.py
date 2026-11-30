#!/usr/bin/env python3
"""Figure 0 — End-to-End Computational Design, Stepwise Refinement & Multi-Oracle Verification Architecture.

Pure Matplotlib publication schematic in the exact figures4papers house style:
- Panel A: 4-Stage End-to-End Architecture & Tool Matrix (Target Engineering -> Multi-Paradigm Generation ->
  Stepwise Surface & Liability Refinement -> 5-Oracle Orthogonal Validation, 10 ns MD & MILP Portfolio).
- Panel B: Quantitative Funnel Cascade on IL-7Rα (3,513 unique generated -> 528 4-model master pool ->
  394 clean chemistry -> 84 strict 4-model consensus / 53 clusters -> 50/53 True AF2-IG -> 20 MILP seats).
- Panel C: Stepwise Refinement Progression (Parent -> Liability Scrubbing -> Interface-Locked Surface MPNN)
  across Four Orthogonal Oracles (ESMFold2, Protenix, Boltz-2, Chai-1) and Chemical Liabilities for C1, C2, C44.

Writes docs/figures/main_fig0_pipeline_architecture.png and .pdf (and copies to /tmp/changjiang_github_stage/docs/figures/).
Strict compliance: zero amino-acid sequences, zero Chinese characters inside figure text, editable vector PDF.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

ROOT = Path("/root/autodl-tmp/changjiang")
STAGE_ROOT = Path("/tmp/changjiang_github_stage")
OUT_DIR = ROOT / "docs" / "figures"
STAGE_OUT_DIR = STAGE_ROOT / "docs" / "figures"

PNG_PATH = OUT_DIR / "main_fig0_pipeline_architecture.png"
PDF_PATH = OUT_DIR / "main_fig0_pipeline_architecture.pdf"

CJK_RE = re.compile(r"[\u3400-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{12,}")


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.tick_params(direction="out", length=3.2, width=1.0, colors=F4P["ink"])


def panel_letter(ax, letter: str, x: float = -0.06, y: float = 1.05) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="black",
        clip_on=False,
    )


def draw_rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.15,
    radius: float = 0.016,
    zorder: int = 2,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#4D4D4D",
    lw: float = 1.35,
    mutation_scale: float = 10.5,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=0.38,head_width=0.22",
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        zorder=zorder,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)


def plot_panel_a(ax) -> None:
    """4-Stage end-to-end computational architecture & tool diagram."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    panel_letter(ax, "A", x=-0.028, y=1.02)
    ax.text(
        0.005,
        1.02,
        "End-to-end multi-paradigm design, stepwise refinement, and orthogonal verification workflow",
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color=F4P["ink"],
        ha="left",
        va="bottom",
    )

    stages = [
        {
            "x": 0.005,
            "w": 0.228,
            "header_bg": "#0F4D92",
            "box_bg": "#F4F8FC",
            "edge": "#0F4D92",
            "title": "Stage I · Target Engineering",
            "subtitle": "Conformational & Steric Lock",
            "cards": [
                ("Wild-Type Crystal Restoration", "3DI3_B_WT_I66 (Thr46 -> Ile66)\n9-state conformer plasticity audit"),
                ("Orthosteric Hotspot Triad", "16 IL-7 epitope residues anchored\nCore triad: Val58, Leu80, Tyr139"),
                ("Glycan & Membrane Envelope", "4x N-glycan shield (N29/N131 >= 8 A)\n9XEA NMR TMD dimer (20x15 states)"),
            ],
            "footer": "Target MSA: ColabFold MMseqs2",
        },
        {
            "x": 0.258,
            "w": 0.228,
            "header_bg": "#3775BA",
            "box_bg": "#F4F9FD",
            "edge": "#3775BA",
            "title": "Stage II · Multi-Origin Design",
            "subtitle": "5 Generative Engines (3,513 Seqs)",
            "cards": [
                ("Diffusion & Co-Generation", "PXDesign-d (backbone + sequence)\nRFdiffusion3 + 0-Cys SolubleMPNN"),
                ("Simplex-APGM Trunk Hallucination", "Mosaic-Boltz2 & Mosaic-Protenix\n19-AA Cys-free simplex (100 soft/20 sharp)"),
                ("AF2 Multimer Backprop & VHH", "BindCraft 4-stage trajectories\n6 zero-liability camelid VHH scaffolds"),
            ],
            "footer": "Hard rule: 0 Cys (minibinder) / 2 Cys (VHH)",
        },
        {
            "x": 0.511,
            "w": 0.228,
            "header_bg": "#2E8B57",
            "box_bg": "#F3FAF5",
            "edge": "#2E8B57",
            "title": "Stage III · Stepwise Refinement",
            "subtitle": "Liability Scrub & Conservative Shell",
            "cards": [
                ("Step 1 · Entropy Liability Scrubbing", "Eliminate NG, NS, DG, DS & NxS/T -> 0\nMax-entropy PSSM site substitution"),
                ("Step 2 · Conservative Shell MPNN", "Freeze interface (< 8 A to epitope)\n1-round outer-shell SolubleMPNN + ESMC"),
                ("Step 3 · Orthogonal Stop-Loss Rule", "Reject multi-round single-model rim drift\nEnforce 4-oracle floor gain (Delta min4 >= 0)"),
            ],
            "footer": "Unlocks parents blocked by chemistry / Chai-1",
        },
        {
            "x": 0.764,
            "w": 0.231,
            "header_bg": "#882255",
            "box_bg": "#FBF5F8",
            "edge": "#882255",
            "title": "Stage IV · 5-Oracle & MILP Slate",
            "subtitle": "Orthogonal Consensus & 10 ns MD",
            "cards": [
                ("5 Independent Structure Oracles", "ESMFold2 (5-seed) + Protenix (3-seed)\nBoltz-2 (3-seed) + Chai-1 + True AF2-IG"),
                ("Peak-Valley & Explicit-Solvent MD", "Wet-lab Q1 filter (0/15 FP, 35/35 TP)\nOpenMM Amber14/TIP3P 10 ns NPT MD"),
                ("SciPy MILP 20-Seat Optimization", "Pairwise ID < 50% conflict graph\nNovelty <= 70% vs. 15,243 reference DB"),
            ],
            "footer": "Final locked portfolio: 20 seats (0 violations)",
        },
    ]

    for idx, st in enumerate(stages):
        x = st["x"]
        w = st["w"]
        # Main container
        draw_rounded_box(ax, x, 0.03, w, 0.94, st["box_bg"], st["edge"], lw=1.2, radius=0.018, zorder=1)
        # Header banner
        draw_rounded_box(ax, x, 0.84, w, 0.13, st["header_bg"], st["edge"], lw=1.0, radius=0.018, zorder=2)
        ax.text(
            x + w / 2,
            0.922,
            st["title"],
            fontsize=7.3,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=3,
        )
        ax.text(
            x + w / 2,
            0.872,
            st["subtitle"],
            fontsize=6.3,
            color="#EAF2F8",
            ha="center",
            va="center",
            zorder=3,
        )

        # Sub-cards inside stage
        card_y_tops = [0.795, 0.555, 0.315]
        card_h = 0.215
        for cy, (ctitle, cbody) in zip(card_y_tops, st["cards"]):
            draw_rounded_box(
                ax,
                x + 0.009,
                cy - card_h,
                w - 0.018,
                card_h,
                "white",
                "#D5DCE2",
                lw=0.85,
                radius=0.012,
                zorder=2,
            )
            # Left accent strip on sub-card
            ax.add_patch(
                Rectangle(
                    (x + 0.009, cy - card_h + 0.01),
                    0.0042,
                    card_h - 0.02,
                    facecolor=st["header_bg"],
                    edgecolor="none",
                    zorder=3,
                )
            )
            ax.text(
                x + 0.019,
                cy - 0.042,
                ctitle,
                fontsize=6.5,
                fontweight="bold",
                color=st["header_bg"],
                ha="left",
                va="center",
                zorder=3,
            )
            ax.text(
                x + 0.019,
                cy - 0.132,
                cbody,
                fontsize=5.85,
                color="#333333",
                ha="left",
                va="center",
                linespacing=1.26,
                zorder=3,
            )

        # Footer pill
        ax.text(
            x + w / 2,
            0.062,
            st["footer"],
            fontsize=5.65,
            fontweight="bold",
            color=st["header_bg"],
            ha="center",
            va="center",
            zorder=3,
        )

        # Connecting arrow to next stage
        if idx < len(stages) - 1:
            x_next = stages[idx + 1]["x"]
            draw_arrow(ax, x + w + 0.003, 0.50, x_next - 0.003, 0.50, color=st["header_bg"], lw=1.6, mutation_scale=11)


def plot_panel_b(ax) -> None:
    """Quantitative multi-stage filtering and refinement funnel on IL-7Rα."""
    panel_letter(ax, "B", x=-0.16, y=1.04)
    ax.set_title("Multi-stage filtering & refinement cascade", loc="left", pad=6, fontsize=8.8, fontweight="bold", color=F4P["ink"])

    steps = [
        ("Raw multi-origin pool (5 engines)", 3513, "#7E93A8", "3,513 unique designs"),
        ("4-oracle scored master pool", 528, "#3775BA", "528 complete 4-model"),
        ("Zero chemical liability & 0 Cys", 394, "#3775BA", "394 clean (NG/DG/NxST=0)"),
        ("Glycan >= 8 A & hotspot triad gate", 393, "#3775BA", "393 steric-clean"),
        ("4-oracle consensus + Stepwise rescue", 84, "#2E8B57", "84 designs (53 clusters)"),
        ("True AF2-IG 5-gate verification", 50, "#00A087", "50/53 pass all 5 gates (94.3%)"),
        ("MILP portfolio (<50% ID, <=70% nov)", 20, "#0F4D92", "20 locked seats (7x10 ns MD)"),
    ]

    labels = [s[0] for s in steps][::-1]
    counts = [s[1] for s in steps][::-1]
    colors = [s[2] for s in steps][::-1]
    annots = [s[3] for s in steps][::-1]

    y = np.arange(len(steps))
    # Use log-compressed bar width for visual clarity while showing exact numbers
    display_w = [np.log10(c + 1) / np.log10(3514) for c in counts]

    bars = ax.barh(y, display_w, height=0.62, color=colors, edgecolor=F4P["ink"], linewidth=0.65, alpha=0.92, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.0, color=F4P["ink"])
    ax.set_xlim(0.0, 1.58)
    ax.set_xticks([0.0, np.log10(21) / np.log10(3514), np.log10(101) / np.log10(3514), np.log10(529) / np.log10(3514), 1.0])
    ax.set_xticklabels(["0", "20", "100", "528", "3,513"], fontsize=6.8)
    ax.set_xlabel("Candidate count (log10 scale)", fontsize=7.5)

    for bar, annot in zip(bars, annots):
        w = bar.get_width()
        ax.text(
            w + 0.025,
            bar.get_y() + bar.get_height() / 2,
            annot,
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="bold",
            color=F4P["ink"],
            zorder=5,
        )

    ax.grid(axis="x", color=F4P["light_gray"], alpha=0.35, lw=0.6, zorder=0)
    despine(ax)


def plot_panel_c(ax) -> None:
    """Before-vs-after stepwise refinement profiles across all 4 orthogonal models + chemical liabilities."""
    panel_letter(ax, "C", x=-0.10, y=1.04)
    ax.set_title(
        "Before vs. after stepwise refinement across 4 orthogonal structure oracles",
        loc="left",
        pad=6,
        fontsize=8.8,
        fontweight="bold",
        color=F4P["ink"],
    )

    # 3 flagship rescued/refined clusters from the final 20-seat portfolio:
    # C1: boltz2_core_L96_b011_r0 (Parent, 1 NG liability) -> boltz2_core_L96_b011_r0__mpnn_surf_6 (10-site shell MPNN, 0 liability)
    # C2: boltz2_core_L80_b002_r0 (Parent, 1 NG liability, PTX=0.699 < 0.75) -> boltz2_core_L80_b002_r0__ng_14 (1-site NG12 repair, PTX=0.780)
    # C44: boltz2_core_L96_b007_r0 (Parent, Chai-1=0.557 < 0.60) -> boltz2_core_L96_b007_r0__mpnn_surf_2 (Surface MPNN, Chai-1=0.722)
    cases = [
        {
            "name": "C1 (Seat #2)\n10-site shell + NG scrub",
            "before": [0.8903, 0.8464, 0.8337, 0.7771],
            "after": [0.9013, 0.8484, 0.8500, 0.8089],
            "chem_before": 1,
            "chem_after": 0,
            "badge": "Chem 1->0 | Chai +0.032",
        },
        {
            "name": "C2 (Seat #1)\n1-site surgical NG12 repair",
            "before": [0.8265, 0.6988, 0.8306, 0.7043],
            "after": [0.8606, 0.7798, 0.8571, 0.7441],
            "chem_before": 1,
            "chem_after": 0,
            "badge": "Chem 1->0 | PTX +0.081",
        },
        {
            "name": "C44 (Seat #8)\nConservative surface MPNN",
            "before": [0.8022, 0.7502, 0.8201, 0.5571],
            "after": [0.8142, 0.8023, 0.8041, 0.7224],
            "chem_before": 0,
            "chem_after": 0,
            "badge": "Gate Rescue | Chai +0.165",
        },
    ]

    oracles = ["ESMFold2", "Protenix", "Boltz-2", "Chai-1"]
    oracle_colors = ["#0F4D92", "#3775BA", "#00A087", "#E69F00"]

    group_centers = np.array([0.0, 1.35, 2.70])
    offsets = np.array([-0.36, -0.12, 0.12, 0.36])
    bar_w = 0.10

    # Reference threshold lines
    ax.axhline(0.75, color="#767676", lw=0.75, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0.60, color="#B64342", lw=0.75, ls=(0, (2, 2)), zorder=1)
    lbl1 = ax.text(-0.58, 0.754, "ipSAE gate 0.75", fontsize=5.8, color="#4D4D4D", ha="left", va="bottom", zorder=6)
    lbl2 = ax.text(-0.58, 0.604, "Chai-1 gate 0.60", fontsize=5.8, color="#B64342", ha="left", va="bottom", zorder=6)
    lbl1.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])
    lbl2.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])

    for g_idx, case in enumerate(cases):
        gc = group_centers[g_idx]
        for m_idx, (b_val, a_val, o_col) in enumerate(zip(case["before"], case["after"], oracle_colors)):
            x_pos = gc + offsets[m_idx]
            # Parent bar (light/hatched)
            ax.bar(
                x_pos - bar_w / 2,
                b_val,
                width=bar_w,
                color="white",
                edgecolor=o_col,
                linewidth=1.0,
                hatch="///",
                alpha=0.85,
                zorder=3,
            )
            # Evolved child bar (solid)
            ax.bar(
                x_pos + bar_w / 2,
                a_val,
                width=bar_w,
                color=o_col,
                edgecolor=F4P["ink"],
                linewidth=0.6,
                alpha=0.95,
                zorder=4,
            )
            # Upward gain arrow or marker above the pair
            delta = a_val - b_val
            if abs(delta) >= 0.025:
                sign = "+" if delta > 0 else ""
                top_y = max(b_val, a_val) + 0.012
                txt = ax.text(
                    x_pos,
                    top_y,
                    f"{sign}{delta:.2f}",
                    fontsize=5.7,
                    fontweight="bold",
                    color="#2E8B57" if delta > 0 else "#B64342",
                    ha="center",
                    va="bottom",
                    zorder=6,
                )
                txt.set_path_effects([pe.withStroke(linewidth=1.8, foreground="white")])

        # Badge pill above each cluster group
        ax.text(
            gc,
            0.955,
            case["badge"],
            fontsize=6.2,
            fontweight="bold",
            color="#0F4D92",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF4FB", edgecolor="#3775BA", lw=0.75),
            zorder=6,
        )

    ax.set_xticks(group_centers)
    ax.set_xticklabels([c["name"] for c in cases], fontsize=6.9, color=F4P["ink"])
    ax.set_ylim(0.48, 1.01)
    ax.set_xlim(-0.62, 3.36)
    ax.set_ylabel("Oracle score (ipSAE / Chai-1 ipTM)", fontsize=7.5)

    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#4D4D4D", hatch="///", lw=0.9, label="Pre-refinement parent"),
        Rectangle((0, 0), 1, 1, facecolor="#0F4D92", edgecolor=F4P["ink"], lw=0.6, label="ESMFold2 ipSAE"),
        Rectangle((0, 0), 1, 1, facecolor="#3775BA", edgecolor=F4P["ink"], lw=0.6, label="Protenix min ipSAE"),
        Rectangle((0, 0), 1, 1, facecolor="#00A087", edgecolor=F4P["ink"], lw=0.6, label="Boltz-2 min ipSAE"),
        Rectangle((0, 0), 1, 1, facecolor="#E69F00", edgecolor=F4P["ink"], lw=0.6, label="Chai-1 ipTM"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
         ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#D5DCE2",
        fontsize=6.0,
        handlelength=1.1,
        columnspacing=0.8,
        borderpad=0.35,
    )
    ax.grid(axis="y", color=F4P["light_gray"], alpha=0.32, lw=0.6, zorder=0)
    despine(ax)


def assert_clean(fig) -> None:
    texts = []
    for artist in fig.findobj(lambda obj: hasattr(obj, "get_text")):
        val = artist.get_text()
        if val:
            texts.append(val)
    blob = "\n".join(texts)
    if CJK_RE.search(blob):
        raise RuntimeError("Chinese text detected inside figure")
    if PEPTIDE_RE.search(blob):
        raise RuntimeError("Amino-acid sequence detected inside figure")


def build() -> None:
    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(10.2, 6.95))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.16, 1.0],
        width_ratios=[1.0, 1.25],
        left=0.055,
        right=0.985,
        top=0.945,
        bottom=0.075,
        hspace=0.30,
        wspace=0.22,
    )

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    plot_panel_a(ax_a)
    plot_panel_b(ax_b)
    plot_panel_c(ax_c)

    assert_clean(fig)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PDF_PATH, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    if STAGE_OUT_DIR.exists():
        shutil.copy2(PNG_PATH, STAGE_OUT_DIR / PNG_PATH.name)
        shutil.copy2(PDF_PATH, STAGE_OUT_DIR / PDF_PATH.name)

    with Image.open(PNG_PATH) as im:
        print(f"WROTE {PNG_PATH} ({im.size[0]}x{im.size[1]}, {PNG_PATH.stat().st_size} bytes)")
    print(f"WROTE {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
