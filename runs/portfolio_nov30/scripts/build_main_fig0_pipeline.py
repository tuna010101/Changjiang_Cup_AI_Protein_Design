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
STAGE_ROOT = Path("/root/autodl-tmp/changjiang_github_stage")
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
    sub = slot.subgridspec(1, 7, width_ratios=[1.10, 0.24, 1.02, 0.25, 1.14, 0.25, 0.98], wspace=0.01)

    stages = [
        {
            "col": 0,
            "color": F4P["blue_dark"],
            "step": "1",
            "title": "Target & epitope",
            "img": load_clean_rgba_on_white(TARGET_RAY, square=False, pad=8),
            "sub_top": "IL-7Rα (PDB 3DI3) · 9 crystal states",
            "lines": [
                "V58 / L80 / Y139 hydrophobic triad",
                "≥ 8.0 Å clearance from 4 N-glycans",
            ],
        },
        {
            "col": 2,
            "color": F4P["blue"],
            "step": "2",
            "title": "De novo generation",
            "img": build_2x2_mosaic(
                [
                    THUMBS_DIR / "C42.png",
                    THUMBS_DIR / "C26.png",
                    THUMBS_DIR / "C105.png",
                    THUMBS_DIR / "C16.png",
                ]
            ),
            "sub_top": "Multi-model · Cysteine-free",
            "lines": [
                "Backbone diffusion & inverse folding",
                "Simplex gradient design (3,513 seqs)",
            ],
        },
        {
            "col": 4,
            "color": F4P["green_dark"],
            "step": "3",
            "title": "Surface redesign",
            "img": build_refinement_triptych(),
            "sub_top": "Core-frozen (< 8 Å) · Distal shell",
            "lines": [
                "Deamidation & N-glycan removal",
                "Preserves cross-model agreement",
            ],
        },
        {
            "col": 6,
            "color": F4P["magenta"],
            "step": "4",
            "title": "Consensus & MD",
            "img": load_clean_rgba_on_white(RENDERS_DIR / "panel_membrane.png", square=True, pad=6),
            "sub_top": "5 predictors · Explicit-solvent MD",
            "lines": [
                "9XEA TM dimer & empirical filter",
                "20 diverse binders (< 50% seq ID)",
            ],
        },
    ]

    transitions = [
        (1, "3,513", "designs"),
        (3, "528→84", "consensus"),
        (5, "53→20", "panel"),
    ]

    first_ax = None
    for st in stages:
        ax = fig.add_subplot(sub[0, st["col"]])
        if first_ax is None:
            first_ax = ax
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        # Crisp top accent rule + unified dark ink title with step badge
        ax.plot([0.01, 0.99], [0.972, 0.972], color=st["color"], lw=2.8, solid_capstyle="butt", clip_on=False)
        ax.text(
            0.01,
            0.896,
            f"{st['step']}  {st['title']}",
            fontsize=12.4,
            fontweight="bold",
            color=st["color"],
            ha="left",
            va="center",
        )
        ax.text(
            0.01,
            0.808,
            st["sub_top"],
            fontsize=9.8,
            color="#334155",
            ha="left",
            va="center",
        )

        # Inset axes for crisp 3D molecular render (extra headroom for Stage 3 labels)
        img_box = [0.01, 0.215, 0.98, 0.51] if st["step"] == "3" else [0.01, 0.215, 0.98, 0.55]
        img_ax = ax.inset_axes(img_box)
        img_ax.imshow(st["img"], interpolation="lanczos")
        img_ax.axis("off")

        if st["step"] == "3":
            img_ax.text(0.15, 1.03, "1-site", transform=img_ax.transAxes, fontsize=9.4, color=F4P["green_dark"], ha="center", va="bottom", fontweight="bold", clip_on=False)
            img_ax.text(0.52, 1.03, "Shell", transform=img_ax.transAxes, fontsize=9.4, color=F4P["blue_dark"], ha="center", va="bottom", fontweight="bold", clip_on=False)
            img_ax.text(0.87, 0.98, "Iterative", transform=img_ax.transAxes, fontsize=9.4, color=F4P["red_dark"], ha="center", va="bottom", fontweight="bold", clip_on=False)

        # Concise two-line typographic callout at bottom
        ax.plot([0.01, 0.99], [0.184, 0.184], color="#CBD5E1", lw=0.95)
        ax.text(0.01, 0.118, st["lines"][0], fontsize=9.6, fontweight="bold", color=F4P["ink"], ha="left", va="center")
        ax.text(0.01, 0.036, st["lines"][1], fontsize=9.4, color="#334155", ha="left", va="center")

    for col_idx, top_num, bot_lbl in transitions:
        ax_t = fig.add_subplot(sub[0, col_idx])
        ax_t.set_xlim(0.0, 1.0)
        ax_t.set_ylim(0.0, 1.0)
        ax_t.axis("off")
        arr = FancyArrowPatch(
            (0.06, 0.50),
            (0.94, 0.50),
            arrowstyle="-|>,head_length=0.38,head_width=0.22",
            mutation_scale=12.0,
            lw=1.75,
            color="#334155",
        )
        ax_t.add_patch(arr)
        ax_t.text(0.50, 0.575, top_num, fontsize=10.4, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")
        ax_t.text(0.50, 0.425, bot_lbl, fontsize=9.4, color="#334155", ha="center", va="top")

    f4p_style.add_panel_label(first_ax, "A", x=0.005, y=1.018, fontsize=17.0)


def load_refinement_pairs() -> list[dict]:
    v4 = pd.read_csv(V4_CSV)
    triage = pd.read_csv(TRIAGE_TSV, sep="\t")

    specs = [
        ("C1", "Distal shell", "boltz2_core_L96_b011_r0", "boltz2_core_L96_b011_r0__mpnn_surf_6", True),
        ("C2", "Deamidation fix", "boltz2_core_L80_b002_r0", "boltz2_core_L80_b002_r0__ng_14", True),
        ("C47", "Outer shell", "run_0_il7ra_core_L90_chunk2_sample_50_seq0_seq0_sample_0", "il7ra_core_L90_rank_5__mpnn_surf_8", False),
        ("C16", "Surface edit", "run_0_il7ra_b3_core_L68_chunk3_sample_33_seq0_seq0_sample_0", "t3c016__r2step_2", False),
        ("C44", "Surface rescue", "boltz2_core_L96_b007_r0", "boltz2_core_L96_b007_r0__mpnn_surf_2", False),
        ("C10", "N-glycan fix", "il7ra_wide_L70_rank_16", "il7ra_wide_L70_rank_16__N41T", True),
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
    ax_orth.axvline(0.75, color=F4P["mid_gray"], lw=1.15, ls=(0, (3.2, 1.8)), zorder=1)
    ax_orth.text(0.743, 0.03, "0.75", transform=ax_orth.get_xaxis_transform(), fontsize=9.5, fontweight="bold", color="#334155", ha="right", va="bottom")

    ax_chai.axvspan(0.52, 0.60, color="#F6CFCB", alpha=0.22, zorder=0, lw=0)
    ax_chai.axvline(0.60, color=F4P["red_dark"], lw=1.15, ls=(0, (3.2, 1.8)), zorder=1)
    ax_chai.text(0.592, 0.03, "0.60", transform=ax_chai.get_xaxis_transform(), fontsize=9.5, fontweight="bold", color=F4P["red_dark"], ha="right", va="bottom")

    for y, r in zip(y_pos, rows):
        col_o = F4P["blue_dark"] if r["cluster"] == "C1" else F4P["green_dark"]
        # Left panel: min(Protenix, Boltz-2)
        ax_orth.plot([r["p_orth"], r["c_orth"]], [y, y], color=col_o, lw=1.8, alpha=0.85, zorder=2)
        if abs(r["c_orth"] - r["p_orth"]) >= 0.012:
            arr = FancyArrowPatch(
                (r["p_orth"], y),
                (r["c_orth"], y),
                arrowstyle="-|>,head_length=0.30,head_width=0.18",
                mutation_scale=9.5,
                lw=1.6,
                color=col_o,
                shrinkA=4.0,
                shrinkB=4.2,
                zorder=3,
            )
            ax_orth.add_patch(arr)
        ax_orth.scatter([r["p_orth"]], [y], s=48, facecolor="white", edgecolor=col_o, linewidth=1.35, zorder=4)
        ax_orth.scatter(
            [r["c_orth"]],
            [y],
            s=64 if r["cluster"] != "C1" else 115,
            marker="*" if r["cluster"] == "C1" else "o",
            facecolor=col_o,
            edgecolor=F4P["ink"],
            linewidth=0.65,
            zorder=5,
        )
        d_orth = r["c_orth"] - r["p_orth"]
        if d_orth >= 0.04:
            txt = ax_orth.text(
                r["c_orth"] + 0.013,
                y,
                f"+{d_orth:.2f}",
                fontsize=9.6,
                fontweight="bold",
                color=F4P["green_dark"],
                ha="left",
                va="center",
                zorder=6,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])

        # Right panel: Chai-1 ipTM
        ax_chai.plot([r["p_chai"], r["c_chai"]], [y, y], color=col_o, lw=1.8, alpha=0.85, zorder=2)
        if abs(r["c_chai"] - r["p_chai"]) >= 0.015:
            arr2 = FancyArrowPatch(
                (r["p_chai"], y),
                (r["c_chai"], y),
                arrowstyle="-|>,head_length=0.30,head_width=0.18",
                mutation_scale=9.5,
                lw=1.6,
                color=col_o,
                shrinkA=4.0,
                shrinkB=4.2,
                zorder=3,
            )
            ax_chai.add_patch(arr2)
        ax_chai.scatter([r["p_chai"]], [y], s=48, facecolor="white", edgecolor=col_o, linewidth=1.35, zorder=4)
        ax_chai.scatter(
            [r["c_chai"]],
            [y],
            s=64 if r["cluster"] != "C1" else 115,
            marker="*" if r["cluster"] == "C1" else "o",
            facecolor=col_o,
            edgecolor=F4P["ink"],
            linewidth=0.65,
            zorder=5,
        )
        d_chai = r["c_chai"] - r["p_chai"]
        if d_chai >= 0.03:
            dx_c = 0.026 if r["cluster"] == "C1" else 0.018
            txt2 = ax_chai.text(
                r["c_chai"] + dx_c,
                y,
                f"+{d_chai:.2f}",
                fontsize=9.6,
                fontweight="bold",
                color=col_o,
                ha="left",
                va="center",
                zorder=6,
            )
            txt2.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])

    ax_orth.set_yticks(y_pos)
    ax_orth.set_yticklabels([r["label"] for r in rows], fontsize=10.2, fontweight="bold", color=F4P["ink"])
    ax_orth.tick_params(axis="x", labelsize=9.6)
    ax_orth.set_xlim(0.67, 0.915)
    ax_orth.set_ylim(-0.62, n - 0.18)
    ax_orth.set_xlabel("min(Protenix, Boltz-2) ipSAE", fontsize=11.0)
    ax_orth.set_title("Score gain", loc="left", pad=12, fontsize=12.6, fontweight="bold")
    despine(ax_orth)

    ax_chai.set_xlim(0.52, 0.925)
    ax_chai.tick_params(axis="x", labelsize=9.6)
    ax_chai.set_xlabel("Chai-1 ipTM", fontsize=11.0)
    ax_chai.tick_params(labelleft=False)
    despine(ax_chai)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=F4P["green_dark"], markeredgewidth=1.3, markersize=6.6, label="Unrefined"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=F4P["green_dark"], markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=6.8, label="Redesigned"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=F4P["blue_dark"], markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=9.6, label="Lead C1"),
    ]
    ax_chai.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        handletextpad=0.28,
        columnspacing=0.65,
    )
    f4p_style.add_panel_label(ax_orth, "B", x=-0.52, y=1.08, fontsize=17.0)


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
    """Authentic 10 ns explicit-solvent OpenMM binder fold Cα RMSD + aligned table & Lead C1 render."""
    sub = slot.subgridspec(1, 2, width_ratios=[1.26, 0.74], wspace=0.04)
    ax = fig.add_subplot(sub[0, 0])
    side = fig.add_subplot(sub[0, 1])

    md_summary = {r["design_id"]: r for r in csv.DictReader(MD_CSV.open())}
    # Unified cross-figure candidate colors: C1 deep navy, C6 steel blue (matches Fig 2!), C2 amber, C47 plum, C42 teal
    trace_specs = [
        ("il7ra_wide_L92_rank_1", "C42", "PXDesign", "#009E73"),
        ("il7ra_core_L90_rank_5__mpnn_surf_8", "C47", "Shell", "#7E579A"),
        ("boltz2_core_L96_b011_r0__mpnn_surf_6", "C1", "Shell", F4P["blue_dark"]),
        ("il7ra_wide_L80_rank_1__mpnn_surf_4", "C6", "Shell", "#3775BA"),
        ("boltz2_core_L80_b002_r0__ng_14", "C2", "1-site", "#D97706"),
    ]

    ax.axhspan(0.0, 2.0, color="#F0FDF4", alpha=0.75, zorder=0, lw=0)
    ax.axhline(2.0, color=F4P["green_dark"], lw=1.05, ls=(0, (3.2, 1.6)), zorder=1)
    ax.text(0.25, 2.06, "≤ 2.0 Å fold retention", fontsize=9.6, fontweight="bold", color=F4P["green_dark"], ha="left", va="bottom")

    traces = []
    for did, clus, tag, color in trace_specs:
        folder = TRAJ_DIR / did
        xyz = read_dcd_xyz(folder / f"{did}_prod.dcd")
        bca = ca_indices(folder / f"{did}_dry.pdb", "B")
        rmsd = binder_ca_rmsd(xyz, bca)[1:]
        time_ns = (np.arange(1, rmsd.size + 1) + 1) * DT_NS
        smooth = rolling_mean(rmsd, 11)
        lw_c = 2.45 if clus == "C1" else 1.85
        ax.plot(time_ns, rmsd, color=color, lw=0.65, alpha=0.14, zorder=2)
        ax.plot(time_ns, smooth, color=color, lw=lw_c, solid_capstyle="round", zorder=4 if clus == "C1" else 3)
        epi_pct = 100.0 * float(md_summary[did]["md_epi16_contact_persistence"])
        traces.append(
            {
                "cluster": clus,
                "tag": tag,
                "color": color,
                "time": time_ns,
                "final": float(smooth[-1]),
                "mean": float(rmsd.mean()),
                "epi_pct": epi_pct,
            }
        )

    # Enlarged, crisp Lead C1 3D callout in open upper-right space above the 2.0 A line
    c1_thumb = load_clean_rgba_on_white(THUMBS_DIR / "C1.png", square=True, pad=4)
    ab_c1 = AnnotationBbox(
        OffsetImage(c1_thumb, zoom=0.068),
        (8.60, 2.39),
        frameon=False,
        box_alignment=(0.5, 0.5),
        pad=0.0,
        zorder=5,
    )
    ax.add_artist(ab_c1)
    ax.text(7.42, 2.39, "Lead C1\n3D fold", fontsize=9.4, fontweight="bold", color=F4P["blue_dark"], ha="right", va="center", linespacing=1.12)

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 2.78)
    ax.tick_params(axis="both", labelsize=9.6)
    ax.set_xlabel("Simulation time (ns)", fontsize=11.0)
    ax.set_ylabel("Binder fold Cα RMSD (Å)", fontsize=11.0)
    ax.set_title("10 ns explicit-solvent MD (5 of 20)", loc="left", pad=12, fontsize=12.6, fontweight="bold")
    despine(ax)
    f4p_style.add_panel_label(ax, "C", x=-0.19, y=1.08, fontsize=17.0)

    # Strict 3-column aligned tabular right-margin callouts
    ends = sorted(traces, key=lambda t: t["final"])
    side.set_xlim(0.0, 1.0)
    side.set_ylim(ax.get_ylim())
    side.axis("off")
    side.text(0.08, 2.46, "ID", fontsize=9.2, fontweight="bold", color="#334155", ha="left", va="center")
    side.text(0.50, 2.46, "RMSD", fontsize=9.2, fontweight="bold", color="#334155", ha="center", va="center")
    side.text(0.98, 2.46, "Epitope", fontsize=9.2, fontweight="bold", color="#334155", ha="right", va="center")
    y_rows = np.linspace(0.32, 2.08, len(ends))
    for item, yr in zip(ends, y_rows):
        side.text(0.08, yr, item["cluster"], fontsize=9.8, fontweight="bold", color=item["color"], ha="left", va="center", zorder=6)
        side.text(0.50, yr, f"{item['mean']:.2f} Å", fontsize=9.8, fontweight="bold", color=item["color"], ha="center", va="center", zorder=6)
        side.text(0.98, yr, f"{item['epi_pct']:.0f}%", fontsize=9.8, fontweight="bold", color=item["color"], ha="right", va="center", zorder=6)
        link = ConnectionPatch(
            xyA=(float(item["time"][-1]), item["final"]),
            coordsA=ax.transData,
            xyB=(0.04, yr),
            coordsB=side.transData,
            color=item["color"],
            alpha=0.55,
            lw=1.0,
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
    fig = plt.figure(figsize=(10.3, 6.8), dpi=300)
    gs_top = fig.add_gridspec(1, 1, left=0.018, right=0.985, top=0.945, bottom=0.505)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.04, 1.08], left=0.132, right=0.985, top=0.410, bottom=0.085, wspace=0.23)

    plot_panel_a(fig, gs_top[0])
    plot_panel_b(fig, gs_bot[0])
    plot_panel_c(fig, gs_bot[1])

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
