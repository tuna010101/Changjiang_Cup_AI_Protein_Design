#!/usr/bin/env python3
"""Figure 1 (main_fig0_pipeline_architecture) — Publication visual workflow,
stepwise parent-to-child refinement, and 10 ns explicit-solvent MD stability.

Follows the exact figures4papers / Nature house style (f4p_style.py):
- Pure white canvas, regular-weight left-aligned titles, top/right spines off,
  frameless legends, editable TrueType vector text (fonttype 42), Unicode symbols
  (→, ≥, ≤, ×, Å, α, −), zero raw amino-acid strings, zero CJK or forbidden tokens.
- Panel A: 4-stage visual molecular workflow compositing studio PyMOL renders
  (3DI3_B WT Ile66 ensemble, 4-scaffold multi-engine mosaic, surgical/outer-shell
  vs. rejected rim spheres, and 9XEA transmembrane homodimer assembly) with
  quantitative funnel transitions on the connecting arrows.
- Panel B: Paired Cleveland dumbbell plot (Pre-refinement parent -> Refined child)
  across min(Protenix, Boltz-2) ipSAE (0.75 gate) and Chai-1 ipTM (0.60 gate)
  for six refined portfolio lineages (C1, C2, C47, C16, C44, C10).
- Panel C: Authentic 500-frame (10 ns) explicit-solvent OpenMM binder fold Cα RMSD
  trajectories with studio PyMOL thumbnail callouts.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import struct
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

ROOT = Path("/root/autodl-tmp/changjiang")
STAGE_ROOT = Path("/tmp/changjiang_github_stage")
OUT_DIR = ROOT / "docs" / "figures"
STAGE_OUT_DIR = STAGE_ROOT / "docs" / "figures"

PNG_PATH = OUT_DIR / "main_fig0_pipeline_architecture.png"
PDF_PATH = OUT_DIR / "main_fig0_pipeline_architecture.pdf"

V4_CSV = ROOT / "runs" / "leaderboard_v4_readonly" / "master_joined_v4.csv"
TRIAGE_TSV = ROOT / "runs" / "portfolio_nov30" / "outsider_triage.tsv"
TRAJ_DIR = ROOT / "runs" / "portfolio_nov30" / "p1_md_openmm" / "trajs"
MD_CSV = ROOT / "runs" / "portfolio_nov30" / "p1_md_openmm" / "md_summary.csv"
THUMBS_DIR = ROOT / "runs" / "portfolio_nov30" / "pymol_renders" / "thumbs"
RENDERS_DIR = ROOT / "runs" / "portfolio_nov30" / "pymol_renders"
TARGET_RAY = ROOT / "runs" / "portfolio_nov30" / "multi_pdb_panel" / "fig0_pymol_ray.png"

CJK_RE = re.compile(r"[\u3400-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{12,}")
FORBIDDEN_RE = re.compile(
    r"5090|GPU|Grok|Astra|Codex|Cursor|Venus|NetSolP|Matwings|Asterfire|subagent|localhost",
    re.I,
)
DT_NS = 0.020


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.tick_params(direction="out", length=3.2, width=1.0, colors=F4P["ink"])


def load_clean_rgba_on_white(path: Path, square: bool = False, pad: int = 8) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im)
    im.close()
    alpha = arr[:, :, 3].astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32) * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])
    flat = rgb.astype(np.uint8)
    mask = np.any(flat < 248, axis=2)
    if mask.any():
        ys = np.flatnonzero(mask.any(axis=1))
        xs = np.flatnonzero(mask.any(axis=0))
        y0 = max(0, int(ys[0]) - pad)
        y1 = min(flat.shape[0], int(ys[-1]) + pad + 1)
        x0 = max(0, int(xs[0]) - pad)
        x1 = min(flat.shape[1], int(xs[-1]) + pad + 1)
        flat = flat[y0:y1, x0:x1]
    if square:
        h, w = flat.shape[:2]
        side = max(h, w)
        canvas = np.full((side, side, 3), 255, dtype=np.uint8)
        yo = (side - h) // 2
        xo = (side - w) // 2
        canvas[yo : yo + h, xo : xo + w] = flat
        return canvas
    return flat


def build_2x2_mosaic(paths: list[Path], cell: int = 340, gap: int = 22) -> np.ndarray:
    canvas = np.full((2 * cell + gap, 2 * cell + gap, 3), 255, dtype=np.uint8)
    coords = [(0, 0), (0, cell + gap), (cell + gap, 0), (cell + gap, cell + gap)]
    for path, (r0, c0) in zip(paths, coords):
        tile_arr = load_clean_rgba_on_white(path, square=True, pad=6)
        tile_img = Image.fromarray(tile_arr).resize((cell, cell), Image.Resampling.LANCZOS)
        canvas[r0 : r0 + cell, c0 : c0 + cell] = np.asarray(tile_img)
    return canvas


def build_refinement_triptych() -> np.ndarray:
    c2 = Image.fromarray(load_clean_rgba_on_white(THUMBS_DIR / "C2.png", square=True, pad=6)).resize(
        (360, 360), Image.Resampling.LANCZOS
    )
    c1 = Image.fromarray(load_clean_rgba_on_white(THUMBS_DIR / "C1.png", square=True, pad=6)).resize(
        (380, 380), Image.Resampling.LANCZOS
    )
    c88 = Image.fromarray(load_clean_rgba_on_white(THUMBS_DIR / "r11c088.png", square=True, pad=6)).resize(
        (290, 290), Image.Resampling.LANCZOS
    )
    # Slightly fade the rejected greedy-rim example on the right so accepted vs. rejected is unmistakable
    c88_arr = (np.asarray(c88, dtype=np.float32) * 0.72 + 255.0 * 0.28).astype(np.uint8)

    w_tot = 360 + 24 + 380 + 30 + 290
    h_tot = 400
    canvas = np.full((h_tot, w_tot, 3), 255, dtype=np.uint8)
    canvas[20:380, 0:360] = np.asarray(c2)
    canvas[10:390, 384:764] = np.asarray(c1)
    canvas[55:345, 794:1084] = c88_arr
    return canvas


def plot_panel_a(fig, slot) -> None:
    """Airy 4-column molecular visual workflow on pure white canvas."""
    sub = slot.subgridspec(1, 7, width_ratios=[1.12, 0.20, 0.96, 0.20, 1.15, 0.20, 0.96], wspace=0.02)

    stages = [
        {
            "col": 0,
            "color": F4P["blue_dark"],
            "step": "1",
            "title": "Target structure & epitope",
            "img": load_clean_rgba_on_white(TARGET_RAY, square=False, pad=10),
            "sub_top": "Ligand-bound IL-7Rα (PDB 3DI3) · 9 crystal states",
            "lines": [
                "Orthosteric IL-7 site & V58/L80/Y139 triad",
                "Steric clearance from 4 N-glycans (≥ 8.0 Å)",
            ],
        },
        {
            "col": 2,
            "color": F4P["blue"],
            "step": "2",
            "title": "De novo sequence & structure",
            "img": build_2x2_mosaic(
                [
                    THUMBS_DIR / "C42.png",
                    THUMBS_DIR / "C26.png",
                    THUMBS_DIR / "C105.png",
                    THUMBS_DIR / "C16.png",
                ]
            ),
            "sub_top": "Heterogeneous generative models · Cysteine-free",
            "lines": [
                "Backbone diffusion & inverse folding",
                "Simplex gradient hallucination (3,513 designs)",
            ],
        },
        {
            "col": 4,
            "color": F4P["green_dark"],
            "step": "3",
            "title": "Conservative surface redesign",
            "img": build_refinement_triptych(),
            "sub_top": "Core-frozen (< 8 Å) · Distal shell editing",
            "lines": [
                "Deamidation & N-glycan motif removal",
                "Cross-model consistency preservation",
            ],
        },
        {
            "col": 6,
            "color": F4P["magenta"],
            "step": "4",
            "title": "Cross-model filtering & MD",
            "img": load_clean_rgba_on_white(RENDERS_DIR / "panel_membrane.png", square=True, pad=8),
            "sub_top": "5 folding predictors · Explicit-solvent MD",
            "lines": [
                "Empirical confidence filter & TM dimer check",
                "20 structurally diverse candidates (< 50% ID)",
            ],
        },
    ]

    transitions = [
        (1, "3,513", "unique\ndesigns"),
        (3, "528 → 84", "cross-model\nconsensus"),
        (5, "53 → 20", "diverse\ncandidates"),
    ]

    first_ax = None
    for st in stages:
        ax = fig.add_subplot(sub[0, st["col"]])
        if first_ax is None:
            first_ax = ax
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        # Crisp top hairline rule + minimalist stage header
        ax.plot([0.03, 0.97], [0.955, 0.955], color=st["color"], lw=2.2, solid_capstyle="butt", clip_on=False)
        ax.text(
            0.03,
            0.895,
            f"{st['step']}  {st['title']}",
            fontsize=9.4,
            fontweight="bold",
            color=st["color"],
            ha="left",
            va="center",
        )
        ax.text(
            0.03,
            0.825,
            st["sub_top"],
            fontsize=7.3,
            color=F4P["dark_gray"],
            ha="left",
            va="center",
        )

        # Inset axes for crisp 3D molecular render
        img_ax = ax.inset_axes([0.03, 0.22, 0.94, 0.56])
        img_ax.imshow(st["img"], interpolation="lanczos")
        img_ax.axis("off")

        if st["step"] == "3":
            # Add tiny crisp checkmarks / cross above the 3 mini-renders
            img_ax.text(0.16, 0.98, "Targeted ✓", transform=img_ax.transAxes, fontsize=6.5, color=F4P["green_dark"], ha="center", va="bottom", fontweight="bold")
            img_ax.text(0.53, 0.98, "Shell ✓", transform=img_ax.transAxes, fontsize=6.5, color=F4P["blue_dark"], ha="center", va="bottom", fontweight="bold")
            img_ax.text(0.87, 0.93, "Iterative ✕", transform=img_ax.transAxes, fontsize=6.5, color=F4P["red_dark"], ha="center", va="bottom", fontweight="bold")

        # Concise two-line typographic callout at bottom
        ax.plot([0.03, 0.97], [0.185, 0.185], color="#E5E8EC", lw=0.8)
        ax.text(0.03, 0.125, st["lines"][0], fontsize=7.2, color=F4P["ink"], ha="left", va="center")
        ax.text(0.03, 0.050, st["lines"][1], fontsize=7.2, color=F4P["dark_gray"], ha="left", va="center")

    for col_idx, top_num, bot_lbl in transitions:
        ax_t = fig.add_subplot(sub[0, col_idx])
        ax_t.set_xlim(0.0, 1.0)
        ax_t.set_ylim(0.0, 1.0)
        ax_t.axis("off")
        arr = FancyArrowPatch(
            (0.08, 0.50),
            (0.92, 0.50),
            arrowstyle="-|>,head_length=0.36,head_width=0.20",
            mutation_scale=10.5,
            lw=1.35,
            color=F4P["mid_gray"],
        )
        ax_t.add_patch(arr)
        ax_t.text(0.50, 0.585, top_num, fontsize=7.6, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")
        ax_t.text(0.50, 0.425, bot_lbl, fontsize=6.5, color=F4P["mid_gray"], ha="center", va="top", linespacing=1.15)

    f4p_style.add_panel_label(first_ax, "A", x=-0.06, y=1.02, fontsize=14)


def load_refinement_pairs() -> list[dict]:
    v4 = pd.read_csv(V4_CSV)
    triage = pd.read_csv(TRIAGE_TSV, sep="\t")

    specs = [
        ("C1", "Distal shell redesign", "boltz2_core_L96_b011_r0", "boltz2_core_L96_b011_r0__mpnn_surf_6", True),
        ("C2", "Deamidation site removal", "boltz2_core_L80_b002_r0", "boltz2_core_L80_b002_r0__ng_14", True),
        ("C47", "Outer-shell redesign", "run_0_il7ra_core_L90_chunk2_sample_50_seq0_seq0_sample_0", "il7ra_core_L90_rank_5__mpnn_surf_8", False),
        ("C16", "Conservative surface edit", "run_0_il7ra_b3_core_L68_chunk3_sample_33_seq0_seq0_sample_0", "t3c016__r2step_2", False),
        ("C44", "Distal surface rescue", "boltz2_core_L96_b007_r0", "boltz2_core_L96_b007_r0__mpnn_surf_2", False),
        ("C10", "N-glycan motif removal", "il7ra_wide_L70_rank_16", "il7ra_wide_L70_rank_16__N41T", True),
    ]

    rows = []
    for clus, desc, par_id, chd_id, chem_scrubbed in specs:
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
                "cluster": clus,
                "label": f"{clus}  {desc}",
                "p_orth": p_orth,
                "c_orth": c_orth,
                "p_chai": p_chai,
                "c_chai": c_chai,
                "chem_scrubbed": chem_scrubbed,
            }
        )
    return rows


def plot_panel_b(fig, slot) -> None:
    """Paired Cleveland dumbbell plot across min(Protenix, Boltz-2) and Chai-1 ipTM."""
    rows = load_refinement_pairs()
    sub = slot.subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)
    ax_orth = fig.add_subplot(sub[0, 0])
    ax_chai = fig.add_subplot(sub[0, 1], sharey=ax_orth)

    n = len(rows)
    y_pos = np.arange(n)[::-1]

    # Threshold shading and vertical reference lines
    ax_orth.axvspan(0.67, 0.75, color="#F6CFCB", alpha=0.22, zorder=0, lw=0)
    ax_orth.axvline(0.75, color=F4P["mid_gray"], lw=0.95, ls=(0, (3.2, 1.8)), zorder=1)
    ax_orth.text(0.746, 0.03, "Cutoff 0.75", transform=ax_orth.get_xaxis_transform(), fontsize=6.6, color=F4P["dark_gray"], ha="right", va="bottom")

    ax_chai.axvspan(0.52, 0.60, color="#F6CFCB", alpha=0.22, zorder=0, lw=0)
    ax_chai.axvline(0.60, color=F4P["red_dark"], lw=0.95, ls=(0, (3.2, 1.8)), zorder=1)
    ax_chai.text(0.596, 0.03, "Cutoff 0.60", transform=ax_chai.get_xaxis_transform(), fontsize=6.6, color=F4P["red_dark"], ha="right", va="bottom")

    for y, r in zip(y_pos, rows):
        col_o = F4P["blue_dark"] if r["cluster"] == "C1" else F4P["green_dark"]
        # Left panel: min(Protenix, Boltz-2)
        ax_orth.plot([r["p_orth"], r["c_orth"]], [y, y], color=col_o, lw=1.5, alpha=0.80, zorder=2)
        if abs(r["c_orth"] - r["p_orth"]) >= 0.012:
            arr = FancyArrowPatch(
                (r["p_orth"], y),
                (r["c_orth"], y),
                arrowstyle="-|>,head_length=0.28,head_width=0.16",
                mutation_scale=8.5,
                lw=1.35,
                color=col_o,
                shrinkA=3.5,
                shrinkB=3.8,
                zorder=3,
            )
            ax_orth.add_patch(arr)
        ax_orth.scatter([r["p_orth"]], [y], s=38, facecolor="white", edgecolor=col_o, linewidth=1.15, zorder=4)
        ax_orth.scatter(
            [r["c_orth"]],
            [y],
            s=52 if r["cluster"] != "C1" else 95,
            marker="*" if r["cluster"] == "C1" else "o",
            facecolor=col_o,
            edgecolor=F4P["ink"],
            linewidth=0.55,
            zorder=5,
        )
        d_orth = r["c_orth"] - r["p_orth"]
        if d_orth >= 0.04:
            txt = ax_orth.text(
                r["c_orth"] + 0.006,
                y,
                f"+{d_orth:.2f}",
                fontsize=6.8,
                fontweight="bold",
                color=F4P["green_dark"],
                ha="left",
                va="center",
                zorder=6,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])

        # Right panel: Chai-1 ipTM
        ax_chai.plot([r["p_chai"], r["c_chai"]], [y, y], color=col_o, lw=1.5, alpha=0.80, zorder=2)
        if abs(r["c_chai"] - r["p_chai"]) >= 0.015:
            arr2 = FancyArrowPatch(
                (r["p_chai"], y),
                (r["c_chai"], y),
                arrowstyle="-|>,head_length=0.28,head_width=0.16",
                mutation_scale=8.5,
                lw=1.35,
                color=col_o,
                shrinkA=3.5,
                shrinkB=3.8,
                zorder=3,
            )
            ax_chai.add_patch(arr2)
        ax_chai.scatter([r["p_chai"]], [y], s=38, facecolor="white", edgecolor=col_o, linewidth=1.15, zorder=4)
        ax_chai.scatter(
            [r["c_chai"]],
            [y],
            s=52 if r["cluster"] != "C1" else 95,
            marker="*" if r["cluster"] == "C1" else "o",
            facecolor=col_o,
            edgecolor=F4P["ink"],
            linewidth=0.55,
            zorder=5,
        )
        d_chai = r["c_chai"] - r["p_chai"]
        if d_chai >= 0.03:
            txt2 = ax_chai.text(
                r["c_chai"] + 0.008,
                y,
                f"+{d_chai:.2f}",
                fontsize=6.8,
                fontweight="bold",
                color=col_o,
                ha="left",
                va="center",
                zorder=6,
            )
            txt2.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])

    ax_orth.set_yticks(y_pos)
    ax_orth.set_yticklabels([r["label"] for r in rows], fontsize=7.6, color=F4P["ink"])
    ax_orth.set_xlim(0.67, 0.885)
    ax_orth.set_ylim(-0.55, n - 0.20)
    ax_orth.set_xlabel("min(Protenix, Boltz-2) ipSAE")
    ax_orth.set_title("Confidence gain from surface redesign", loc="left", pad=12)
    despine(ax_orth)

    ax_chai.set_xlim(0.52, 0.875)
    ax_chai.set_xlabel("Chai-1 ipTM")
    ax_chai.tick_params(labelleft=False)
    despine(ax_chai)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=F4P["green_dark"], markeredgewidth=1.15, markersize=5.4, label="Unrefined"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=F4P["green_dark"], markeredgecolor=F4P["ink"], markeredgewidth=0.55, markersize=5.6, label="Redesigned"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=F4P["blue_dark"], markeredgecolor=F4P["ink"], markeredgewidth=0.55, markersize=7.8, label="Lead C1"),
    ]
    ax_chai.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.01, 1.03),
        ncol=3,
        frameon=False,
        fontsize=6.7,
        handletextpad=0.25,
        columnspacing=0.75,
    )
    f4p_style.add_panel_label(ax_orth, "B", x=-0.38, y=1.09, fontsize=14)


def read_dcd_xyz(path: Path) -> np.ndarray:
    data = path.read_bytes()
    pos = 0

    def record() -> bytes:
        nonlocal pos
        (nbytes,) = struct.unpack_from("<i", data, pos)
        pos += 4
        blob = data[pos : pos + nbytes]
        pos += nbytes
        (end,) = struct.unpack_from("<i", data, pos)
        pos += 4
        if nbytes != end:
            raise RuntimeError(f"Broken DCD record in {path.name}")
        return blob

    header = record()
    nframes = struct.unpack("<21i", header)[1]
    record()
    natom = struct.unpack("<i", record()[:4])[0]
    xyz = np.empty((nframes, natom, 3), dtype=np.float64)
    for frame in range(nframes):
        record()
        xyz[frame, :, 0] = np.frombuffer(record(), dtype="<f4")
        xyz[frame, :, 1] = np.frombuffer(record(), dtype="<f4")
        xyz[frame, :, 2] = np.frombuffer(record(), dtype="<f4")
    return xyz


def ca_indices(pdb: Path, chain: str) -> np.ndarray:
    found = []
    idx = 0
    with pdb.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[12:16].strip() == "CA" and line[21] == chain:
                found.append(idx)
            idx += 1
    return np.asarray(found, dtype=int)


def binder_ca_rmsd(xyz: np.ndarray, binder: np.ndarray) -> np.ndarray:
    mobile = xyz[:, binder, :]
    target = mobile[0]
    centered = mobile - mobile.mean(axis=1)[:, None, :]
    target_c = target - target.mean(axis=0)
    cov = np.einsum("fni,nj->fij", centered, target_c)
    left, _, right = np.linalg.svd(cov)
    rot = left @ right
    flipped = np.linalg.det(rot) < 0
    if np.any(flipped):
        left = left.copy()
        left[flipped, :, -1] *= -1.0
        rot = left @ right
    aligned = np.einsum("fni,fij->fnj", centered, rot) + target.mean(axis=0)
    delta = aligned - target
    return np.sqrt((delta * delta).sum(axis=2).mean(axis=1))


def rolling_mean(vals: np.ndarray, window: int = 11) -> np.ndarray:
    pad = window // 2
    padded = np.pad(vals, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def plot_panel_c(fig, slot) -> None:
    """Authentic 10 ns explicit-solvent OpenMM binder fold Cα RMSD + PyMOL callouts."""
    sub = slot.subgridspec(1, 2, width_ratios=[1.42, 0.62], wspace=0.02)
    ax = fig.add_subplot(sub[0, 0])
    side = fig.add_subplot(sub[0, 1])

    md_summary = {r["design_id"]: r for r in csv.DictReader(MD_CSV.open())}
    trace_specs = [
        ("il7ra_wide_L92_rank_1", "C42", "PXDesign", F4P["green"]),
        ("il7ra_core_L90_rank_5__mpnn_surf_8", "C47", "Shell", F4P["purple"]),
        ("boltz2_core_L96_b011_r0__mpnn_surf_6", "C1", "Shell", F4P["blue_dark"]),
        ("il7ra_wide_L80_rank_1__mpnn_surf_4", "C6", "Shell", F4P["amber"]),
        ("boltz2_core_L80_b002_r0__ng_14", "C2", "1-site", F4P["red"]),
    ]

    ax.axhspan(0.0, 2.0, color=F4P["green_pale"], alpha=0.80, zorder=0, lw=0)
    ax.axhline(2.0, color=F4P["green_dark"], lw=0.85, ls=(0, (3.2, 1.6)), zorder=1)
    ax.text(0.22, 2.06, "≤ 2.0 Å fold retention", fontsize=7.0, color=F4P["green_dark"], ha="left", va="bottom")

    traces = []
    for did, clus, tag, color in trace_specs:
        folder = TRAJ_DIR / did
        xyz = read_dcd_xyz(folder / f"{did}_prod.dcd")
        bca = ca_indices(folder / f"{did}_dry.pdb", "B")
        rmsd = binder_ca_rmsd(xyz, bca)[1:]
        time_ns = (np.arange(1, rmsd.size + 1) + 1) * DT_NS
        smooth = rolling_mean(rmsd, 11)
        ax.plot(time_ns, rmsd, color=color, lw=0.65, alpha=0.18, zorder=2)
        ax.plot(time_ns, smooth, color=color, lw=1.85, solid_capstyle="round", zorder=3)
        epi_pct = 100.0 * float(md_summary[did]["md_epi16_contact_persistence"])
        traces.append(
            {
                "cluster": clus,
                "tag": tag,
                "color": color,
                "time": time_ns,
                "final": float(rmsd[time_ns >= 9.0].mean()),
                "mean": float(rmsd.mean()),
                "epi_pct": epi_pct,
            }
        )

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 2.65)
    ax.set_xlabel("Simulation time (ns)")
    ax.set_ylabel("Binder fold Cα RMSD (Å)")
    ax.set_title("10 ns explicit-solvent MD (20/20 stable)", loc="left", pad=10)
    despine(ax)
    f4p_style.add_panel_label(ax, "C", x=-0.16, y=1.08, fontsize=14)

    # Monotonic non-crossing right-margin callouts with 3D PyMOL thumbnails
    ends = sorted(traces, key=lambda t: t["final"])
    side.set_xlim(0.0, 1.0)
    side.set_ylim(ax.get_ylim())
    side.axis("off")
    y_rows = np.linspace(0.32, 2.30, len(ends))
    for item, yr in zip(ends, y_rows):
        thumb_arr = load_clean_rgba_on_white(THUMBS_DIR / f"{item['cluster']}.png", square=True, pad=4)
        ab = AnnotationBbox(
            OffsetImage(thumb_arr, zoom=0.048),
            (0.13, yr),
            frameon=False,
            box_alignment=(0.5, 0.5),
            pad=0.0,
            annotation_clip=False,
            zorder=5,
        )
        side.add_artist(ab)
        side.text(
            0.28,
            yr,
            f"{item['cluster']}\n{item['mean']:.2f} Å · {item['epi_pct']:.0f}% contacts",
            fontsize=6.8,
            color=item["color"],
            ha="left",
            va="center",
            linespacing=1.18,
            zorder=6,
        )
        link = ConnectionPatch(
            xyA=(float(item["time"][-1]), item["final"]),
            coordsA=ax.transData,
            xyB=(0.02, yr),
            coordsB=side.transData,
            color=F4P["mid_gray"],
            lw=0.65,
            zorder=1,
        )
        link.set_clip_on(False)
        fig.add_artist(link)


def assert_clean(fig) -> None:
    texts = []
    for artist in fig.findobj(lambda obj: hasattr(obj, "get_text")):
        val = artist.get_text()
        if val:
            texts.append(val)
    blob = "\n".join(texts)
    if CJK_RE.search(blob):
        raise RuntimeError("CJK text inside figure")
    if PEPTIDE_RE.search(blob):
        raise RuntimeError("Amino-acid sequence inside figure")
    if FORBIDDEN_RE.search(blob):
        raise RuntimeError(f"Forbidden token inside figure: {FORBIDDEN_RE.search(blob).group(0)}")
    if "->" in blob or ">=" in blob or "<=" in blob:
        raise RuntimeError("Raw ASCII arrow/comparison inside figure; use Unicode")


def build() -> None:
    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(13.6, 8.1), dpi=300)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.12, 1.0],
        left=0.075,
        right=0.985,
        top=0.955,
        bottom=0.075,
        hspace=0.28,
    )
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.10, 1.05], wspace=0.22)

    plot_panel_a(fig, outer[0])
    plot_panel_b(fig, bottom[0])
    plot_panel_c(fig, bottom[1])

    assert_clean(fig)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(PDF_PATH, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    if STAGE_OUT_DIR.exists():
        shutil.copy2(PNG_PATH, STAGE_OUT_DIR / PNG_PATH.name)
        shutil.copy2(PDF_PATH, STAGE_OUT_DIR / PDF_PATH.name)

    with Image.open(PNG_PATH) as im:
        print(f"WROTE {PNG_PATH} ({im.size[0]}x{im.size[1]}, {PNG_PATH.stat().st_size} bytes)")
    print(f"WROTE {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
