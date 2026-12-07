#!/usr/bin/env python3
"""Main Figure 1: Nine-panel (A-I) Nature-style computational design & validation overview.

Pure white background, despined empirical axes, unframed 3D Studio-PyMOL renders,
and zero rounded UI dashboard boxes.

Panels (3 x 3 grid):
  A: Target D1-D2 cleft, N-glycan shield & superimposed 0-Cys generative folds
  B: Core-locked (< 8.0 A) two-zone conservative surface redesign on Lead C1
  C: Six-stage quantitative candidate attrition funnel (3,513 -> 20 leads)
  D: Generative methodology & chain-length composition across 53 clean clusters
  E: Paired orthogonal interface confidence gain from outer-shell redesign
  F: Five-predictor cross-network consensus profile across the 20 selected leads
  G: 10 ns explicit-solvent MD binder fold C-alpha RMSD trajectories (n = 20)
  H: 10 ns MD epitope contact persistence vs. inter-chain H-bonds + salt bridges
  I: Unframed Studio-PyMOL 3D complexes of diverse non-redundant portfolio leads
"""

from __future__ import annotations

import os
import re
import shutil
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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style
from f4p_style import F4P

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
V2_ASSETS = PORT / "pymol_renders/v2_assets"
V4_CSV = ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv"
TRIAGE_TSV = PORT / "outsider_triage.tsv"
FUNNEL_TSV = PORT / "funnel_report.tsv"
AF2_TRUE_CSV = PORT / "p1_af2ig_true_ig/af2ig_true_summary.csv"
MD_SUM_CSV = PORT / "p1_md_openmm/md_summary.csv"
TRAJ_DIR = PORT / "p1_md_openmm"

OUT_DIR = ROOT / "docs/figures"
STAGE_OUT_DIR = Path("/root/autodl-tmp/changjiang_github_stage/docs/figures")
PNG_PATH = OUT_DIR / "main_fig0_pipeline_architecture.png"
PDF_PATH = OUT_DIR / "main_fig0_pipeline_architecture.pdf"

DT_NS = 0.02
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{15,}")
FORBIDDEN_RE = re.compile(
    r"(?i)\b(5090|grok|astra|codex|cursor|venusg|netsolp|matwings|asterfire|subagent|gpu)\b"
)

ROUTE_ORDER = ["PXDesign", "Mosaic-Boltz2", "Surface redesign", "BindCraft", "Mosaic-Protenix", "RFdiffusion3"]
LENGTH_BINS = ["≤70", "71–80", "81–90", "≥91"]
LENGTH_COL = {"≤70": "#0F4D92", "71–80": "#3775BA", "81–90": "#009E73", "≥91": "#D9822B"}


def despine(ax, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"], labelsize=9.2)
    if grid:
        ax.grid(True, color="#E2E8F0", alpha=0.58, linewidth=0.65, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def panel_hdr(ax, letter: str, title: str, x_let: float = -0.145, x_tit: float = 0.0, y: float = 1.06) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.2, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=10,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=11.6, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=10,
    )


def load_cropped_rgb(path: Path, pad: int = 8) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    mask = np.any(arr < 248, axis=2)
    if not mask.any():
        return arr
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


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


def length_bin(L: int) -> str:
    if L <= 70:
        return "≤70"
    if L <= 80:
        return "71–80"
    if L <= 90:
        return "81–90"
    return "≥91"


def load_refinement_pairs() -> list[dict]:
    v4 = pd.read_csv(V4_CSV)
    triage = pd.read_csv(TRIAGE_TSV, sep="\t")
    specs = [
        ("Lead C1", "boltz2_core_L96_b011_r0", "boltz2_core_L96_b011_r0__mpnn_surf_6"),
        ("C2", "boltz2_core_L80_b002_r0", "boltz2_core_L80_b002_r0__ng_14"),
        ("C44", "boltz2_core_L96_b007_r0", "boltz2_core_L96_b007_r0__mpnn_surf_2"),
        ("C47", "run_0_il7ra_core_L90_chunk2_sample_50_seq0_seq0_sample_0", "il7ra_core_L90_rank_5__mpnn_surf_8"),
        ("C16", "run_0_il7ra_b3_core_L68_chunk3_sample_33_seq0_seq0_sample_0", "t3c016__r2step_2"),
        ("C10", "iltz_placeholder" if False else "il7ra_wide_L70_rank_16", "il7ra_wide_L70_rank_16__N41T"),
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


def rolling_mean(vals: np.ndarray, window: int = 13) -> np.ndarray:
    pad = window // 2
    padded = np.pad(vals, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def assert_clean(fig) -> None:
    texts = [a.get_text() for a in fig.findobj(lambda o: hasattr(o, "get_text")) if a.get_text()]
    blob = "\n".join(texts)
    if CJK_RE.search(blob):
        raise RuntimeError("CJK text inside figure")
    if PEPTIDE_RE.search(blob):
        raise RuntimeError("Amino-acid sequence inside figure")
    if FORBIDDEN_RE.search(blob):
        raise RuntimeError(f"Forbidden token inside figure: {FORBIDDEN_RE.search(blob).group(0)}")


def build() -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["font.family"] = "Lato"

    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    funnel["selected"] = funnel["decision"].astype(str).str.startswith("selected")
    funnel["family"] = [map_family(r, o) for r, o in zip(funnel["route"], funnel["origin_family"])]
    funnel["bin"] = funnel["length"].astype(int).map(length_bin)

    md_cols = ["md_epi16_contact_persistence", "md_hbond_mean", "md_saltbridge_mean", "md_binder_internal_rmsd_A"]
    md_sum = pd.read_csv(MD_SUM_CSV)[["design_id", *md_cols]]
    base_sel = funnel.loc[funnel["selected"]].drop(columns=[c for c in md_cols if c in funnel.columns])
    sel_df = base_sel.merge(md_sum, on="design_id", how="left")
    if sel_df["md_epi16_contact_persistence"].isna().any():
        raise RuntimeError("Missing MD summary metrics after merge")
    if len(sel_df) != 20:
        raise RuntimeError(f"Expected 20 selected rows, got {len(sel_df)}")

    fig = plt.figure(figsize=(15.8, 11.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        3, 3,
        width_ratios=[1.02, 1.05, 1.05],
        height_ratios=[1.02, 0.96, 0.98],
        left=0.058, right=0.982, top=0.945, bottom=0.058,
        wspace=0.28, hspace=0.36,
    )
    fx_w = [pe.withStroke(linewidth=2.8, foreground="white")]

    # ==================================================================
    # Panel A: Unframed 3D IL-7Ra + superimposed 0-Cys generative ensemble
    # ==================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_axis_off()
    img_a = load_cropped_rgb(V2_ASSETS / "fig1_stage1_ensemble.png", pad=8)
    ax_a.imshow(img_a, interpolation="lanczos")
    ha_h, ha_w = img_a.shape[:2]
    ax_a.set_xlim(-ha_w * 0.16, ha_w * 1.12)
    ax_a.set_ylim(ha_h * 1.06, -ha_h * 0.04)

    t_gly = ax_a.text(-ha_w * 0.14, ha_h * 0.56, "N29 / N131\nglycans", fontsize=9.0, fontweight="bold", color="#6A3D9A", ha="left", va="center")
    t_gly.set_path_effects(fx_w)
    ax_a.plot([ha_w * 0.14, ha_w * 0.42], [ha_h * 0.56, ha_h * 0.56], color="#6A3D9A", lw=1.1)

    t_cleft = ax_a.text(-ha_w * 0.14, ha_h * 0.22, "IL-7Rα D1–D2\nectodomain", fontsize=9.0, fontweight="bold", color="#475569", ha="left", va="center")
    t_cleft.set_path_effects(fx_w)
    ax_a.plot([ha_w * 0.18, ha_w * 0.40], [ha_h * 0.22, ha_h * 0.22], color="#64748B", lw=1.1)

    t_ens = ax_a.text(ha_w * 0.78, ha_h * 1.03, "3,513 unique 0-Cys scaffolds (6 families)", fontsize=8.9, fontweight="bold", color="#0F4D92", ha="center", va="bottom")
    t_ens.set_path_effects(fx_w)
    panel_hdr(ax_a, "A", "0-Cys de novo generation on IL-7Rα", x_let=-0.08, x_tit=0.04)

    # ==================================================================
    # Panel B: Unframed 3D Core-locked (< 8.0 A) shell redesign
    # ==================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_axis_off()
    img_b = load_cropped_rgb(V2_ASSETS / "fig1_stage2_shell.png", pad=8)
    ax_b.imshow(img_b, interpolation="lanczos")
    hb_h, hb_w = img_b.shape[:2]
    ax_b.set_xlim(-hb_w * 0.16, hb_w * 1.24)
    ax_b.set_ylim(hb_h * 1.08, -hb_h * 0.05)

    t_core = ax_b.text(-hb_w * 0.14, hb_h * 0.80, "Frozen core\n(< 8.0 Å, navy)", fontsize=9.0, fontweight="bold", color="#0F4D92", ha="left", va="center")
    t_core.set_path_effects(fx_w)
    ax_b.plot([hb_w * 0.22, hb_w * 0.50], [hb_h * 0.80, hb_h * 0.72], color="#0F4D92", lw=1.15)

    t_sh = ax_b.text(hb_w * 1.22, hb_h * 0.15, "Edited shell\n(≥ 8.0 Å, gold)", fontsize=9.0, fontweight="bold", color="#B45309", ha="right", va="center")
    t_sh.set_path_effects(fx_w)
    ax_b.plot([hb_w * 0.88, hb_w * 0.75], [hb_h * 0.17, hb_h * 0.21], color="#D97706", lw=1.15)

    ax_b.text(hb_w * 0.50, hb_h * 1.05, "Hotspot triad locked · Chemical liabilities scrubbed", fontsize=8.7, fontweight="bold", color="#334155", ha="center", va="bottom")
    panel_hdr(ax_b, "B", "Core-locked conservative shell redesign", x_let=-0.08, x_tit=0.04)

    # ==================================================================
    # Panel C: Six-stage quantitative attrition waterfall
    # ==================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c, grid=True)
    ax_c.yaxis.grid(False)

    stages = [
        ("Unique 0-Cys designs", 3513, "3,513"),
        ("4-model master pool", 528, "528"),
        ("Clean chemistry", 394, "394 (0 Cys/liab.)"),
        ("N-glycan & cleft clear", 393, "393 (≥ 8 Å)"),
        ("4-model consensus", 84, "84 (51 clusters)"),
        ("AF2-IG & MILP panel", 20, "20 (< 50% ID)"),
    ]
    yc = np.arange(len(stages))[::-1]
    vals_c = [s[1] for s in stages]
    cols_c = ["#94A3B8", "#64748B", "#3B82F6", "#2563EB", "#009E73", "#0F4D92"]
    ax_c.barh(yc, vals_c, height=0.56, color=cols_c, edgecolor="none", zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(10, 14000)
    for yi, (_nm, v, lab) in zip(yc, stages):
        ax_c.text(v * 1.16, yi, lab, va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F4D92" if v == 20 else F4P["ink"])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[0] for s in stages], fontsize=9.1, fontweight="bold")
    ax_c.get_yticklabels()[-1].set_color("#0F4D92")
    ax_c.set_xlabel("Retained candidates (log scale)", fontsize=10.4)
    panel_hdr(ax_c, "C", "Multi-stage selection attrition", x_let=-0.18, x_tit=0.0)

    # ==================================================================
    # Panel D: Generative family & chain-length composition (n = 53)
    # ==================================================================
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d, grid=True)
    ax_d.yaxis.grid(False)

    counts = {(fam, b): 0 for fam in ROUTE_ORDER for b in LENGTH_BINS}
    for r in funnel.itertuples(index=False):
        counts[(r.family, r.bin)] += 1
    yd = np.arange(len(ROUTE_ORDER), dtype=float)
    left = np.zeros(len(ROUTE_ORDER))
    for b in LENGTH_BINS:
        h = np.array([counts[(f, b)] for f in ROUTE_ORDER], dtype=float)
        ax_d.barh(yd, h, left=left, height=0.56, color=LENGTH_COL[b], edgecolor="white", linewidth=0.6, label=b, zorder=3)
        left += h
    for i, tot in enumerate(left):
        ax_d.text(tot + 0.7, i, f"{int(tot)}", va="center", ha="left", fontsize=9.0, fontweight="bold", color=F4P["ink"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(ROUTE_ORDER, fontsize=9.1, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 42)
    ax_d.set_xlabel("Cluster representatives (n = 53)", fontsize=10.4)
    ax_d.legend(loc="lower right", frameon=False, ncol=2, fontsize=8.2, title="Length (aa)", title_fontsize=8.5, columnspacing=0.7, handlelength=1.0)
    panel_hdr(ax_d, "D", "Generative origins & chain lengths", x_let=-0.18, x_tit=0.0)

    # ==================================================================
    # Panel E: Paired orthogonal gain from surface redesign
    # ==================================================================
    sub_e = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)
    ax_e1 = fig.add_subplot(sub_e[0, 0])
    ax_e2 = fig.add_subplot(sub_e[0, 1], sharey=ax_e1)
    pairs = load_refinement_pairs()
    ye = np.arange(len(pairs))[::-1]

    ax_e1.axvline(0.75, color="#94A3B8", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    ax_e2.axvline(0.60, color="#94A3B8", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    for y, r in zip(ye, pairs):
        col = "#0F4D92" if r["is_lead"] else "#009E73"
        for ax_cur, pv, cv in ((ax_e1, r["p_orth"], r["c_orth"]), (ax_e2, r["p_chai"], r["c_chai"])):
            ax_cur.plot([pv, cv], [y, y], color="#94A3B8", lw=1.4, zorder=2)
            if abs(cv - pv) >= 0.016:
                ax_cur.add_patch(
                    FancyArrowPatch(
                        (pv, y), (cv, y),
                        arrowstyle="-|>,head_length=0.25,head_width=0.14",
                        mutation_scale=8.5, lw=1.4, color=col, shrinkA=3.5, shrinkB=4.0, zorder=3,
                    )
                )
            ax_cur.scatter([pv], [y], s=40, facecolor="white", edgecolor="#64748B", linewidth=1.2, zorder=4)
            ax_cur.scatter(
                [cv], [y],
                s=105 if r["is_lead"] else 46,
                marker="*" if r["is_lead"] else "o",
                facecolor=col, edgecolor=F4P["ink"], linewidth=0.6, zorder=5,
            )

    ax_e1.set_yticks(ye)
    ax_e1.set_yticklabels([r["label"] for r in pairs], fontsize=9.2, fontweight="bold")
    ax_e1.get_yticklabels()[0].set_color("#0F4D92")
    ax_e1.set_xlim(0.68, 0.88)
    ax_e1.set_xticks([0.70, 0.78, 0.86])
    ax_e1.set_xlabel("Orthogonal ipSAE", fontsize=10.2)
    despine(ax_e1, grid=False)

    ax_e2.set_xlim(0.53, 0.86)
    ax_e2.set_xticks([0.60, 0.70, 0.80])
    ax_e2.set_xlabel("Chai-1 ipTM", fontsize=10.2)
    ax_e2.tick_params(labelleft=False)
    despine(ax_e2, grid=False)
    ax_e2.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#64748B", markeredgewidth=1.2, markersize=5.8, label="Before"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#009E73", markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=6.0, label="After"),
        ],
        loc="lower right", frameon=False, fontsize=8.3, handletextpad=0.25,
    )
    panel_hdr(ax_e1, "E", "Conservative shell redesign gain", x_let=-0.34, x_tit=0.0)

    # ==================================================================
    # Panel F: Five-predictor consensus profile across 20 selected leads
    # ==================================================================
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f, grid=True)
    ax_f.xaxis.grid(False)

    pred_cols = ["esm_mean", "ptx_min_med", "btz_min_med", "chai_med", "true_ig_binder_plddt_mean"]
    pred_names = ["ESM2\nipSAE", "Protenix\nipSAE", "Boltz-2\nipSAE", "Chai-1\nipTM", "AF2-IG\npLDDT"]
    xf = np.arange(len(pred_cols))
    mat_f = sel_df[pred_cols].to_numpy(dtype=float)

    for row_vals in mat_f:
        ax_f.plot(xf, row_vals, color="#94A3B8", alpha=0.35, lw=1.0, zorder=2)
    q25_f, q50_f, q75_f = np.percentile(mat_f, [25, 50, 75], axis=0)
    ax_f.fill_between(xf, q25_f, q75_f, color="#DBEAFE", alpha=0.65, zorder=2)
    ax_f.plot(xf, q50_f, color="#3B82F6", lw=1.5, ls="--", zorder=3, label="20-panel median (IQR)")

    c1_f = sel_df.loc[sel_df["cluster_raw"].eq(1), pred_cols].iloc[0].to_numpy(dtype=float)
    c42_f = sel_df.loc[sel_df["cluster_raw"].eq(42), pred_cols].iloc[0].to_numpy(dtype=float)
    ax_f.plot(xf, c42_f, color="#009E73", marker="o", ms=5.0, lw=1.9, zorder=4, label="C42")
    ax_f.plot(xf, c1_f, color="#0F4D92", marker="*", ms=8.5, lw=2.2, zorder=5, label="Lead C1")

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(pred_names, fontsize=8.6, fontweight="bold")
    ax_f.set_ylim(0.58, 0.99)
    ax_f.set_ylabel("Normalized confidence score", fontsize=10.4)
    ax_f.legend(loc="lower left", frameon=False, fontsize=8.3, handlelength=1.3)
    panel_hdr(ax_f, "F", "Five-predictor cross-network agreement", x_let=-0.16, x_tit=0.0)

    # ==================================================================
    # Panel G: 10 ns explicit-solvent MD backbone fold RMSD (n = 20)
    # ==================================================================
    ax_g = fig.add_subplot(gs[2, 0])
    despine(ax_g, grid=True)

    selected_ids = sel_df["design_id"].astype(str).tolist()
    all_curves = []
    hero_curves = {}
    time_ns = None
    for did in selected_ids:
        folder = TRAJ_DIR / did
        xyz = read_dcd_xyz(folder / f"{did}_prod.dcd")
        bca = ca_indices(folder / f"{did}_dry.pdb", "B")
        rmsd = binder_ca_rmsd(xyz, bca)[1:]
        if time_ns is None:
            time_ns = (np.arange(1, rmsd.size + 1) + 1) * DT_NS
        sm = rolling_mean(rmsd, 13)
        all_curves.append(sm)
        if did == "boltz2_core_L96_b011_r0__mpnn_surf_6":
            hero_curves["C1"] = (sm, float(rmsd.mean()))
        elif did == "il7ra_wide_L92_rank_1":
            hero_curves["C42"] = (sm, float(rmsd.mean()))

    mat_g = np.vstack(all_curves)
    q25_g, q50_g, q75_g = np.percentile(mat_g, [25, 50, 75], axis=0)
    ax_g.axhline(2.0, color="#94A3B8", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    ax_g.text(9.8, 2.04, "2.0 Å", fontsize=8.6, color="#475569", ha="right", va="bottom")
    ax_g.fill_between(time_ns, q25_g, q75_g, color="#DCE6F2", alpha=0.88, lw=0, zorder=2)
    ax_g.plot(time_ns, q50_g, color="#64748B", lw=1.2, ls=(0, (2.4, 1.5)), zorder=3)

    c42_sm, c42_mu = hero_curves["C42"]
    c1_sm, c1_mu = hero_curves["C1"]
    ax_g.plot(time_ns, c42_sm, color="#009E73", lw=1.9, zorder=4, label=f"C42 ({c42_mu:.2f} Å)")
    ax_g.plot(time_ns, c1_sm, color="#0F4D92", lw=2.25, zorder=5, label=f"Lead C1 ({c1_mu:.2f} Å)")
    ax_g.legend(
        handles=[
            Line2D([0], [0], color="#0F4D92", lw=2.25, label=f"Lead C1 ({c1_mu:.2f} Å)"),
            Line2D([0], [0], color="#009E73", lw=1.9, label=f"C42 ({c42_mu:.2f} Å)"),
            Patch(facecolor="#DCE6F2", edgecolor="#64748B", linewidth=0.7, label="20-panel IQR"),
        ],
        loc="upper left", frameon=False, fontsize=8.4, handlelength=1.3,
    )
    ax_g.set_xlim(0.0, 10.0)
    ax_g.set_ylim(0.45, 2.60)
    ax_g.set_xlabel("Simulation time (ns)", fontsize=10.4)
    ax_g.set_ylabel("Binder fold Cα RMSD (Å)", fontsize=10.4)
    panel_hdr(ax_g, "G", "10 ns explicit-solvent MD fold stability", x_let=-0.16, x_tit=0.0)

    # ==================================================================
    # Panel H: MD epitope contact persistence vs. polar contacts (n=20)
    # ==================================================================
    gs_h = gs[2, 1].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.06)
    ax_h = fig.add_subplot(gs_h[0, 0])
    cax_h = fig.add_subplot(gs_h[0, 1])
    despine(ax_h, grid=True)

    polar_tot = sel_df["md_hbond_mean"].astype(float) + sel_df["md_saltbridge_mean"].astype(float)
    epi_pct = 100.0 * sel_df["md_epi16_contact_persistence"].astype(float)
    ipae_vals = sel_df["true_ig_ipae_A_mean"].astype(float)

    cmap_h = LinearSegmentedColormap.from_list("ipae_rev", ["#0F4D92", "#2563EB", "#60A5FA", "#CBD5E1"])
    norm_h = Normalize(vmin=float(ipae_vals.min()), vmax=float(ipae_vals.max()))

    sc_h = ax_h.scatter(
        polar_tot, epi_pct,
        c=ipae_vals, cmap=cmap_h, norm=norm_h,
        s=56, edgecolors=F4P["ink"], linewidths=0.65, zorder=4,
    )
    r_c1 = sel_df.loc[sel_df["cluster_raw"].eq(1)].iloc[0]
    c1_pol = float(r_c1["md_hbond_mean"] + r_c1["md_saltbridge_mean"])
    c1_ep = 100.0 * float(r_c1["md_epi16_contact_persistence"])
    ax_h.scatter([c1_pol], [c1_ep], s=195, marker="*", facecolors="#0F4D92", edgecolors="#E69F00", linewidths=1.5, zorder=6)

    for cid_k, lbl_k, (dx_k, dy_k), ha_k in (
        (1, "Lead C1", (-12, 2), "right"),
        (42, "C42", (10, -4), "left"),
    ):
        rk = sel_df.loc[sel_df["cluster_raw"].eq(cid_k)].iloc[0]
        px_k = float(rk["md_hbond_mean"] + rk["md_saltbridge_mean"])
        py_k = 100.0 * float(rk["md_epi16_contact_persistence"])
        ann_h = ax_h.annotate(
            lbl_k, xy=(px_k, py_k), xytext=(dx_k, dy_k), textcoords="offset points",
            fontsize=8.8, fontweight="bold", color="#0F4D92" if cid_k == 1 else "#047857",
            ha=ha_k, va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.85, "color": "#64748B"}, zorder=7,
        )
        ann_h.set_path_effects(fx_w)

    ax_h.set_xlim(5.8, 16.4)
    ax_h.set_ylim(52.5, 95.5)
    ax_h.set_xlabel("Mean inter-chain H-bonds + salt bridges", fontsize=10.4)
    ax_h.set_ylabel("Epitope contact persistence (%)", fontsize=10.4)
    panel_hdr(ax_h, "H", "MD interface persistence & polar network", x_let=-0.16, x_tit=0.0)

    cb_h = fig.colorbar(sc_h, cax=cax_h)
    cax_h.grid(False)
    cb_h.outline.set_linewidth(0.75)
    cb_h.outline.set_edgecolor("#94A3B8")
    cb_h.ax.tick_params(labelsize=8.2, length=2.4, width=0.8)
    cb_h.set_label("AF2-IG ipAE (Å)", fontsize=9.2)

    # ==================================================================
    # Panel I: Unframed 2x2 Studio-PyMOL 3D portfolio complexes
    # ==================================================================
    ax_i = fig.add_subplot(gs[2, 2])
    ax_i.set_axis_off()
    panel_hdr(ax_i, "I", "Diverse selected 0-Cys complexes", x_let=-0.08, x_tit=0.04)

    sub_i = gs[2, 2].subgridspec(2, 2, wspace=0.04, hspace=0.15)
    quartet = [
        ("cpx_C1.png",  "Lead C1 (96 aa · 0.99 Å)", "#0F4D92"),
        ("cpx_C42.png", "C42 (92 aa · 0.76 Å)",     "#009E73"),
        ("cpx_C26.png", "C26 (75 aa · BindCraft)",  "#7E579A"),
        ("cpx_C2.png",  "C2 (80 aa · Surgical)",    "#B45309"),
    ]
    for idx_q, (fn, cap, col_q) in enumerate(quartet):
        rq, cq = divmod(idx_q, 2)
        ax_q = fig.add_subplot(sub_i[rq, cq])
        ax_q.set_axis_off()
        ax_q.imshow(load_cropped_rgb(V2_ASSETS / fn, pad=6), interpolation="lanczos")
        ax_q.text(0.50, -0.03, cap, transform=ax_q.transAxes, fontsize=8.5, fontweight="bold", color=col_q, ha="center", va="top", clip_on=False)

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


if __name__ == "__main__":
    build()
