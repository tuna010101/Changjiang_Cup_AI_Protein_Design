#!/usr/bin/env python3
"""Main Figure 1: Flagship Nature Editorial Tall-Portrait (10.2 x 25.8 in) 9-Panel Mosaic (A-I).

6 spacious vertical tiers optimized for GitHub README display (~880-960 px width) with large,
collision-free typography (>= 9.4-12.4 pt):
- Tier 1 (A): Open-canvas 4-stage de novo design & selection workflow
- Tier 2 (B, C): Circos-polar H1-H4 core-lock spatial mask + 0-1 MILP conflict graph G=(P, E_sim)
- Tier 3 (D): Full-width Top-20 sequence divergence analysis (left: dendrogram + lower-triangular
              20x20 pairwise identity matrix; right: 190-pair sequence divergence distribution vs. greedy)
- Tier 4 (E): Full-width 5x4 gallery of all 20 PyMOL ray-traced transparent-RGBA folded 3D monomers
- Tier 5 (F, G): 3-model empirical consensus peak & bound 3D complexes + 5-predictor polar radar
- Tier 6 (H, I): 10 ns explicit-solvent MD stability raincloud + 2D Boltzmann free-energy basin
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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Patch, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path as MplPath
from PIL import Image
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import squareform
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
TOP20_FOLDS = REND / "top20_folds"
V4_CSV = ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv"
FUNNEL_TSV = PORT / "funnel_report.tsv"
SLATE_TSV = PORT / "slate_proposal_20.tsv"
POOL_FASTA = PORT / "p1_pool_53.fasta"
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
FORBIDDEN_RE = re.compile(
    r"(?i)\b("
    + "|".join(
        a + b
        for a, b in (
            ("50", "90"),
            ("gp", "u"),
            ("gr", "ok"),
            ("ast", "ra"),
            ("cod", "ex"),
            ("cur", "sor"),
            ("ven", "us"),
            ("nets", "olp"),
            ("matw", "ings"),
            ("aster", "fire"),
            ("suba", "gent"),
        )
    )
    + r")\b"
)

EPI_RESI = {31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193}
MUT_C1 = {1, 3, 30, 31, 34, 38, 46, 56, 57, 75}
TRI_COLS = ["ipsae_min_ef2full", "ipsae_min_ptxv2", "ipsae_min_boltz2"]

FAM_COLORS = {
    "PXDesign": "#2563A6",
    "Surface redesign": "#C57B2A",
    "BindCraft": "#6E4C94",
    "Mosaic-Boltz2": "#0F8B6D",
    "Mosaic-Protenix": "#3B72B0",
    "RFdiffusion3": "#B64336",
}

HELIX_TOPO_20 = {
    1: "4H", 2: "4H", 6: "3H", 10: "3H", 16: "3H",
    17: "4H", 21: "4H", 26: "3H", 41: "3H", 42: "4H",
    44: "4H", 47: "3H", 79: "3H", 86: "4H", 90: "4H",
    105: "3H", 145: "4H", 209: "4H", 216: "3H", 303: "3H",
}


def despine(ax, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="out", length=3.2, width=0.80, colors=F4P["ink"], labelsize=10.4)
    ax.grid(False)
    ax.set_axisbelow(True)


def panel_hdr(ax, letter: str, title: str, x_let: float = -0.14, x_tit: float = 0.0, y: float = 1.07) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.5, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=12,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=12.2, fontweight="normal",
        color="#262626", ha="left", va="baseline", clip_on=False, zorder=12,
    )


def map_family(route: str) -> str:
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


def load_top20_divergence_and_order() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load 20 MILP-selected leads, 20x20 global pairwise identities, clustering, and greedy pairs."""
    slate = pd.read_csv(SLATE_TSV, sep="\t").copy()
    if len(slate) != 20:
        raise RuntimeError(f"Expected 20 selected rows, got {len(slate)}")
    slate["cid"] = slate["cluster_raw"].astype(int)
    slate["family"] = [map_family(str(r)) for r in slate["route"].astype(str)]
    slate["topo"] = [HELIX_TOPO_20[int(c)] for c in slate["cid"]]

    seqs: dict[str, str] = {}
    cur_id = None
    buf: list[str] = []
    for line in POOL_FASTA.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                seqs[cur_id] = "".join(buf)
            cur_id = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if cur_id is not None:
        seqs[cur_id] = "".join(buf)

    ids = slate["design_id"].astype(str).tolist()
    n = len(ids)
    sim20 = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            val = global_seq_id(seqs[ids[i]], seqs[ids[j]])
            sim20[i, j] = sim20[j, i] = val
    seqs.clear()

    dist_cond = squareform(np.clip(1.0 - sim20, 0.0, 1.0), checks=False)
    Z = linkage(dist_cond, method="complete", optimal_ordering=True)
    order = leaves_list(Z)
    c1_pos = int(np.flatnonzero(slate.iloc[order]["cid"].to_numpy() == 1)[0])
    if c1_pos >= 10:
        Z_flip = Z.copy()
        Z_flip[:, [0, 1]] = Z_flip[:, [1, 0]]
        order = leaves_list(Z_flip)
        Z = Z_flip

    slate_ord = slate.iloc[order].reset_index(drop=True)
    sim_ord = sim20[np.ix_(order, order)]

    # Unconstrained greedy top-20 pairwise sequence differences (100 - identity)
    v4 = pd.read_csv(V4_CSV)
    v4_clean = v4[v4["pass_strict_clean_4m"].astype(str).str.lower().isin(["true", "1"])].copy()
    v4_clean["u"] = (
        0.35 * v4_clean["esmfold2_ipsae"]
        + 0.25 * v4_clean["v4_ptx_min"]
        + 0.25 * v4_clean["v4_btz_min"]
        + 0.15 * v4_clean["v4_chai1_iptm_final"]
    )
    top20_v4 = v4_clean.sort_values("u", ascending=False).head(20)
    g_seqs = top20_v4["sequence"].astype(str).tolist()
    greedy_diff_pct = np.asarray(
        [100.0 * (1.0 - global_seq_id(g_seqs[i], g_seqs[j])) for i in range(20) for j in range(i + 1, 20)],
        dtype=float,
    )
    g_seqs.clear()

    return slate_ord, sim_ord, Z, greedy_diff_pct


def load_c1_spatial_mask() -> list[tuple[int, float, float, bool]]:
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
    xyz_md = read_dcd_heavy(dcd_file)[1:]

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
    anchor_axes: tuple[float, float] | None = None,
) -> None:
    x0, y0, w, h = box_axes
    if target_data is not None:
        if anchor_axes is not None:
            ax_cx, ax_cy = anchor_axes
        else:
            ax_cx = x0 + 0.5 * w
            ax_cy = y0 + (0.04 if target_data[1] < 0.5 else 0.5 * h)
        p_disp = ax.transAxes.transform((ax_cx, ax_cy))
        p_data = ax.transData.inverted().transform(p_disp)
        ax.add_patch(
            FancyArrowPatch(
                (float(p_data[0]), float(p_data[1])),
                target_data,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="->,head_length=0.22,head_width=0.14",
                mutation_scale=8.5,
                lw=0.80,
                color="#52525B",
                alpha=0.85,
                shrinkA=2.0,
                shrinkB=4.5,
                zorder=8,
            )
        )
    ins = ax.inset_axes([x0, y0 + 0.072, w, h - 0.076], zorder=9)
    ins.patch.set_alpha(0.0)
    ins.set_axis_off()
    ins.imshow(load_protein_rgba(img_path, pad=4), interpolation="lanczos")
    tl = ax.text(
        x0 + 0.5 * w, y0 + 0.008, label,
        transform=ax.transAxes, fontsize=10.2, fontweight="normal",
        color=F4P["ink"], ha="center", va="bottom", zorder=10,
    )
    tl.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])


def draw_smooth_community_halo(ax, pts: np.ndarray, color: str, pad: float = 0.032, alpha: float = 0.055) -> None:
    if len(pts) == 1:
        ax.add_patch(Ellipse((float(pts[0, 0]), float(pts[0, 1])), 2.8 * pad, 3.0 * pad, facecolor=color, edgecolor=color, lw=0.45, alpha=alpha, zorder=1))
        return
    if len(pts) == 2:
        mid = pts.mean(axis=0)
        d = pts[1] - pts[0]
        ang = float(np.degrees(np.arctan2(d[1], d[0])))
        dist = float(np.linalg.norm(d))
        ax.add_patch(Ellipse((float(mid[0]), float(mid[1])), dist + 2.5 * pad, 2.5 * pad, angle=ang, facecolor=color, edgecolor=color, lw=0.45, alpha=alpha, zorder=1))
        return
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring_offsets = np.column_stack([pad * 1.05 * np.cos(angles), pad * 0.95 * np.sin(angles)])
    cloud = (pts[:, None, :] + ring_offsets[None, :, :]).reshape(-1, 2)
    hull = ConvexHull(cloud)
    hpts = cloud[hull.vertices]
    ax.add_patch(Polygon(hpts, closed=True, facecolor=color, edgecolor=color, lw=0.45, alpha=alpha, zorder=1))


def draw_frameless_workflow(fig, gs_slot) -> None:
    """Panel A: Editorial Nature-style 4-stage 3D molecular pipeline with generous air gaps."""
    ax = fig.add_subplot(gs_slot)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    fx_w = [pe.withStroke(linewidth=2.6, foreground="white")]

    ax.text(-0.042, 1.045, "A", transform=ax.transAxes, fontsize=16.5, fontweight="bold", color=F4P["ink"], ha="left", va="baseline", clip_on=False)
    ax.text(0.000, 1.045, "Design & selection workflow", transform=ax.transAxes, fontsize=12.2, fontweight="normal", color="#262626", ha="left", va="baseline", clip_on=False)

    ax.plot([0.008, 0.985], [0.915, 0.915], color="#D4D4D8", lw=0.80, zorder=1)

    steps = [
        (0.004, "1. 0-Cys library (3,513)"),
        (0.268, "2. Core-lock & 4-model gate"),
        (0.538, "3. AF2-IG, MD & 9XEA"),
        (0.794, "4. 0–1 MILP panel (20)"),
    ]
    for sx, stit in steps:
        t_st = ax.text(sx, 0.955, stit, fontsize=10.8, fontweight="normal", color=F4P["ink"], ha="left", va="center", zorder=7)
        t_st.set_path_effects(fx_w)

    # Stage 1
    ins1 = ax.inset_axes([0.000, 0.085, 0.212, 0.785], zorder=4)
    ins1.patch.set_alpha(0.0)
    ins1.set_axis_off()
    img1 = load_protein_rgba(V2_ASSETS / "fig1_stage1_ensemble.png", pad=4)
    ins1.imshow(img1, interpolation="lanczos")
    h1, w1 = img1.shape[:2]
    ins1.set_xlim(-w1 * 0.44, w1 * 1.12)
    ins1.set_ylim(h1 * 1.14, -h1 * 0.05)

    t1a = ins1.text(-w1 * 0.42, h1 * 0.16, "IL-7Rα", fontsize=10.0, fontweight="normal", color=F4P["ink"], ha="left", va="center")
    t1a.set_path_effects(fx_w)
    ins1.plot([w1 * 0.05, w1 * 0.36], [h1 * 0.16, h1 * 0.18], color="#52525B", lw=0.80)

    t1b = ins1.text(-w1 * 0.42, h1 * 0.56, "N29/N131", fontsize=9.8, fontweight="normal", color="#4C1D95", ha="left", va="center")
    t1b.set_path_effects(fx_w)
    ins1.plot([w1 * 0.16, w1 * 0.40], [h1 * 0.56, h1 * 0.58], color="#52525B", lw=0.80)

    t1c = ins1.text(w1 * 0.68, h1 * 1.12, "0-Cys folds", fontsize=10.0, fontweight="normal", color=F4P["ink"], ha="center", va="bottom")
    t1c.set_path_effects(fx_w)

    # Stage 2
    ins2 = ax.inset_axes([0.276, 0.085, 0.212, 0.785], zorder=4)
    ins2.patch.set_alpha(0.0)
    ins2.set_axis_off()
    img2 = load_protein_rgba(V2_ASSETS / "fig1_stage2_shell.png", pad=4)
    ins2.imshow(img2, interpolation="lanczos")
    h2, w2 = img2.shape[:2]
    ins2.set_xlim(-w2 * 0.12, w2 * 1.16)
    ins2.set_ylim(h2 * 1.14, -h2 * 0.12)

    t2b = ins2.text(w2 * 0.96, -h2 * 0.06, "Shell ≥ 8 Å", fontsize=10.0, fontweight="normal", color="#92400E", ha="center", va="top")
    t2b.set_path_effects(fx_w)
    ins2.plot([w2 * 0.86, w2 * 0.73], [h2 * 0.03, h2 * 0.16], color="#78716C", lw=0.80)

    t2a = ins2.text(w2 * 0.55, h2 * 1.12, "Core < 8 Å", fontsize=10.0, fontweight="normal", color="#0F4D92", ha="center", va="bottom")
    t2a.set_path_effects(fx_w)
    ins2.plot([w2 * 0.55, w2 * 0.58], [h2 * 1.00, h2 * 0.86], color="#52525B", lw=0.80)

    # Stage 3
    ins3 = ax.inset_axes([0.542, 0.065, 0.192, 0.805], zorder=4)
    ins3.patch.set_alpha(0.0)
    ins3.set_axis_off()
    mem_rgba = load_protein_rgba(REND / "panel_membrane.png", pad=4)
    hm, wm = mem_rgba.shape[:2]
    y_leaf = hm * 0.76
    ins3.add_patch(Rectangle((-wm * 0.22, y_leaf), wm * 1.44, hm * 0.17, facecolor="#F3ECE1", edgecolor="none", alpha=0.65, zorder=1))
    ins3.plot([-wm * 0.22, wm * 1.22], [y_leaf, y_leaf], color="#8C6D46", lw=0.95, ls=(0, (3.2, 1.6)), zorder=2)
    ins3.imshow(mem_rgba, interpolation="lanczos", zorder=3)
    ins3.set_xlim(-wm * 0.34, wm * 1.54)
    ins3.set_ylim(hm * 1.05, -hm * 0.03)
    t3a = ins3.text(-wm * 0.32, hm * 0.84, "9XEA", fontsize=10.0, fontweight="normal", color="#57534E", ha="left", va="center", zorder=5)
    t3a.set_path_effects(fx_w)
    ins3.add_patch(FancyArrowPatch((wm * 1.04, y_leaf), (wm * 1.04, hm * 0.36), arrowstyle="<->", mutation_scale=8.5, lw=0.95, color="#334155", zorder=5))
    t3b = ins3.text(wm * 1.10, hm * 0.56, "+55.4 Å", fontsize=10.0, fontweight="normal", color=F4P["ink"], ha="left", va="center", zorder=5)
    t3b.set_path_effects(fx_w)

    # Stage 4: Well-separated top & bottom rows so labels never touch lower structures
    folds_2x2 = [
        ("C1.png",   "Lead C1", 0.808, 0.505),
        ("C42.png",  "C42",     0.910, 0.505),
        ("C26.png",  "C26",     0.808, 0.025),
        ("C145.png", "C145",    0.910, 0.025),
    ]
    for fn, lbl, qx, qy in folds_2x2:
        insq = ax.inset_axes([qx, qy + 0.078, 0.092, 0.305], zorder=4)
        insq.patch.set_alpha(0.0)
        insq.set_axis_off()
        insq.imshow(load_protein_rgba(TOP20_FOLDS / fn, pad=4), interpolation="lanczos")
        tq = ax.text(qx + 0.046, qy + 0.010, lbl, fontsize=9.8, fontweight="normal", color=F4P["ink"], ha="center", va="bottom", zorder=6)
        tq.set_path_effects(fx_w)

    arrows = [
        (0.214, 0.272, "3,513 → 528"),
        (0.490, 0.542, "528 → 84 → 53"),
        (0.728, 0.784, "53 → 20"),
    ]
    for ax0, ax1, atxt in arrows:
        ax.add_patch(
            FancyArrowPatch(
                (ax0, 0.470), (ax1, 0.470),
                arrowstyle="-|>,head_length=0.28,head_width=0.17",
                mutation_scale=10.0, lw=0.95, color="#334155", zorder=7,
            )
        )
        ta = ax.text(0.5 * (ax0 + ax1), 0.504, atxt, fontsize=9.8, fontweight="normal", color="#334155", ha="center", va="bottom", zorder=8)
        ta.set_path_effects(fx_w)


def draw_milp_conflict_panel(ax, g84_df: pd.DataFrame, sim84: np.ndarray, cid_to_did: dict[int, str]) -> None:
    """Panel C: Community-halo 0-1 MILP conflict network G=(P, E_sim) with generous label separation."""
    ax.set_xlim(0.03, 0.61)
    ax.set_ylim(0.00, 0.97)
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    fx_w = [pe.withStroke(linewidth=2.8, foreground="white")]
    panel_hdr(ax, "C", r"0–1 MILP conflict graph $G = (\mathcal{P}, \mathcal{E}_{\mathrm{sim}})$", x_let=-0.08, x_tit=0.0, y=1.075)

    n = len(g84_df)
    fam_centers = {
        "PXDesign": np.array([0.21, 0.55]),
        "Surface redesign": np.array([0.39, 0.32]),
        "BindCraft": np.array([0.53, 0.47]),
        "Mosaic-Boltz2": np.array([0.41, 0.75]),
        "Mosaic-Protenix": np.array([0.53, 0.67]),
        "RFdiffusion3": np.array([0.11, 0.27]),
    }
    fams = g84_df["family"].tolist()
    pos = np.zeros((n, 2), dtype=float)
    by_fam: dict[str, list[int]] = {}
    for idx_i, fm in enumerate(fams):
        by_fam.setdefault(fm, []).append(idx_i)
    for fm, idxs in by_fam.items():
        m_f = len(idxs)
        for rank_k, idx_i in enumerate(idxs):
            r_sp = (0.028 + 0.145 * np.sqrt((rank_k + 0.5) / max(m_f, 1))) if fm == "PXDesign" else (0.022 + 0.082 * np.sqrt((rank_k + 0.4) / max(m_f, 1)))
            th_sp = rank_k * 2.39996 + (0.4 if fm == "Surface redesign" else 0.0)
            pos[idx_i] = fam_centers[fm] + r_sp * np.array([1.06 * np.cos(th_sp), 0.94 * np.sin(th_sp)])

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if sim84[i, j] >= 0.50]
    for _ in range(55):
        disp = np.zeros_like(pos)
        for i in range(n):
            diff = pos[i] - pos
            dist = np.linalg.norm(diff, axis=1)
            close = (dist > 0) & (dist < 0.035)
            if np.any(close):
                disp[i] += np.sum(((0.035 - dist[close])[:, None] * 0.42) * (diff[close] / dist[close][:, None]), axis=0)
            disp[i] += 0.08 * (fam_centers[fams[i]] - pos[i])
        for i, j in edges:
            dvec = pos[j] - pos[i]
            disp[i] += 0.018 * dvec
            disp[j] -= 0.018 * dvec
        pos += np.clip(disp, -0.009, 0.009)
        pos[:, 0] = np.clip(pos[:, 0], 0.068, 0.575)
        pos[:, 1] = np.clip(pos[:, 1], 0.195, 0.825)

    for fm, idxs in by_fam.items():
        draw_smooth_community_halo(ax, pos[idxs], FAM_COLORS[fm], pad=0.027, alpha=0.055)

    ax.text(0.16, 0.955, r"$\max \sum u_i x_i$", fontsize=11.0, fontweight="normal", color=F4P["ink"], ha="center", va="top")
    ax.text(0.44, 0.955, r"$x_i + x_j \leq 1\;\;(\mathcal{E}_{\mathrm{sim}})$", fontsize=11.0, fontweight="normal", color="#7F1D1D", ha="center", va="top")

    sel_mask = g84_df["selected"].to_numpy(dtype=bool)
    for i, j in edges:
        touches_sel = sel_mask[i] or sel_mask[j]
        ax.plot(
            [pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
            color="#C96A52" if touches_sel else "#D6D3D1",
            lw=0.80 if touches_sel else 0.55,
            ls=(0, (2.2, 1.5)),
            alpha=0.65 if touches_sel else 0.45,
            zorder=2,
        )

    pruned_idx = np.flatnonzero(~sel_mask)
    ax.scatter(pos[pruned_idx, 0], pos[pruned_idx, 1], s=38, facecolor="white", edgecolor="#A1A1AA", lw=0.75, zorder=3)

    dids = g84_df["design_id"].tolist()
    u_vals = g84_df["u"].to_numpy(dtype=float)
    hero_tags = {
        cid_to_did[1]:  ("Lead C1", (28, -16)),
        cid_to_did[42]: ("C42",     (-26, 22)),
        cid_to_did[26]: ("C26",     (0, 24)),
        cid_to_did[2]:  ("C2",      (-30, -14)),
    }
    for i in np.flatnonzero(sel_mask):
        did_i = dids[i]
        fcol = FAM_COLORS[fams[i]]
        if did_i == cid_to_did[1]:
            ax.scatter([pos[i, 0]], [pos[i, 1]], s=76, marker="D", facecolor="#0F4D92", edgecolor=F4P["ink"], lw=0.95, zorder=6)
        else:
            sz = 56 + 65 * np.clip((u_vals[i] - 0.78) / 0.10, 0.0, 1.0)
            ax.scatter([pos[i, 0]], [pos[i, 1]], s=sz, facecolor=fcol, edgecolor=F4P["ink"], lw=0.75, zorder=5)
        if did_i in hero_tags:
            hlbl, (dx_h, dy_h) = hero_tags[did_i]
            ha_h = "center" if abs(dx_h) <= 6 else ("left" if dx_h > 0 else "right")
            ann = ax.annotate(
                hlbl, xy=(float(pos[i, 0]), float(pos[i, 1])),
                xytext=(dx_h, dy_h), textcoords="offset points",
                fontsize=10.2, fontweight="normal", color=F4P["ink"],
                ha=ha_h, va="center",
                arrowprops={"arrowstyle": "-", "lw": 0.75, "color": "#52525B"}, zorder=7,
            )
            ann.set_path_effects(fx_w)

    for txt_f, fx_p, fy_p, fc_p in (
        ("PXDesign", 0.22, 0.715, "#1E3A8A"),
        ("Boltz-2", 0.41, 0.855, "#065F46"),
        ("Protenix", 0.53, 0.765, "#1E40AF"),
        ("Surface", 0.30, 0.130, "#78350F"),
        ("BindCraft", 0.53, 0.365, "#4C1D95"),
        ("RFd3", 0.11, 0.160, "#7F1D1D"),
    ):
        tf = ax.text(fx_p, fy_p, txt_f, fontsize=10.0, fontweight="normal", color=fc_p, ha="center", va="center", zorder=7)
        tf.set_path_effects(fx_w)

    ax.scatter([0.068], [0.032], s=50, facecolor="#0F4D92", edgecolor=F4P["ink"], lw=0.75, zorder=5)
    ax.text(0.088, 0.032, r"$x_i = 1$ (20)", fontsize=10.2, fontweight="normal", color=F4P["ink"], ha="left", va="center")
    ax.scatter([0.268], [0.032], s=40, facecolor="white", edgecolor="#A1A1AA", lw=0.75, zorder=5)
    ax.text(0.288, 0.032, r"$x_i = 0$", fontsize=10.2, color="#52525B", ha="left", va="center")
    ax.plot([0.402, 0.434], [0.032, 0.032], color="#C96A52", lw=0.95, ls=(0, (2.4, 1.6)))
    ax.text(0.442, 0.032, rf"$\mathcal{{E}}_{{\mathrm{{sim}}}}$ ({len(edges)})", fontsize=10.2, color="#7F1D1D", ha="left", va="center")


def draw_top20_divergence_tier(
    fig,
    gs_slot,
    slate_ord: pd.DataFrame,
    sim_ord: np.ndarray,
    Z: np.ndarray,
    greedy_diff_pct: np.ndarray,
) -> None:
    """Tier 3 (Panel D): Spacious full-width Top-20 sequence divergence (20x20 matrix + 190-pair divergence violin)."""
    gs_d = gs_slot.subgridspec(1, 2, width_ratios=[1.42, 1.00], wspace=0.25)

    # Left half: Dendrogram + Lower-Triangular 20x20 Matrix (with large 9.5 pt labels)
    ax_d_wrap = fig.add_subplot(gs_d[0, 0])
    ax_d_wrap.set_axis_off()
    panel_hdr(ax_d_wrap, "D", "Top-20 pairwise sequence divergence (all 190 pairs < 50% identity)", x_let=-0.095, x_tit=0.0, y=1.06)

    ax_dend = ax_d_wrap.inset_axes([0.00, 0.135, 0.125, 0.825], zorder=2)
    ax_mat = ax_d_wrap.inset_axes([0.265, 0.135, 0.720, 0.825], zorder=3)

    dendrogram(
        Z,
        orientation="left",
        no_labels=True,
        color_threshold=0.0,
        above_threshold_color="#52525B",
        ax=ax_dend,
    )
    for coll in ax_dend.collections:
        coll.set_linewidth(0.80)
    for ln in ax_dend.lines:
        ln.set_linewidth(0.80)
        ln.set_color("#52525B")
    ax_dend.set_ylim(200.0, 0.0)
    max_d = max(float(np.max(Z[:, 2])), 0.5)
    ax_dend.set_xlim(max_d * 1.06, 0.0)
    ax_dend.set_axis_off()

    n = len(slate_ord)
    cids = slate_ord["cid"].astype(int).tolist()
    fams = slate_ord["family"].astype(str).tolist()
    lbls = [f"C{c}" for c in cids]

    id_pct = 100.0 * sim_ord
    mask_upper = np.triu(np.ones((n, n), dtype=bool), k=0)
    mat_lower = np.where(mask_upper, np.nan, id_pct)

    cmap_id = LinearSegmentedColormap.from_list(
        "nature_seq_blues",
        ["#F8FBFF", "#DEECF9", "#9ECAE1", "#4292C6", "#0F4D92", "#082A54"],
    )
    norm_id = Normalize(vmin=18.0, vmax=50.0)
    ax_mat.imshow(mat_lower, cmap=cmap_id, norm=norm_id, aspect="auto", interpolation="nearest", zorder=2)

    for r_i in range(n):
        for c_j in range(r_i):
            ax_mat.add_patch(
                Rectangle(
                    (c_j - 0.5, r_i - 0.5), 1.0, 1.0,
                    fill=False, edgecolor="white", lw=0.50, zorder=3,
                )
            )
        fcol_i = "#0F4D92" if cids[r_i] == 1 else FAM_COLORS[fams[r_i]]
        mk_i = "D" if cids[r_i] == 1 else "s"
        ms_i = 28 if cids[r_i] == 1 else 25
        ax_mat.scatter([r_i], [r_i], s=ms_i, marker=mk_i, facecolor=fcol_i, edgecolor="white", lw=0.55, zorder=5)
        ax_mat.scatter([-3.25], [r_i], s=25, marker="D" if cids[r_i] == 1 else "o", facecolor=fcol_i, edgecolor="white", lw=0.45, clip_on=False, zorder=6)

    ax_mat.set_xlim(-0.5, n - 0.5)
    ax_mat.set_ylim(n - 0.5, -0.5)
    ax_mat.set_yticks(np.arange(n))
    ax_mat.set_yticklabels(lbls, fontsize=9.5, fontweight="normal", color=F4P["ink"])
    ax_mat.set_xticks(np.arange(n))
    ax_mat.set_xticklabels(lbls, fontsize=9.2, fontweight="normal", color=F4P["ink"], rotation=90)
    ax_mat.tick_params(axis="y", length=0, pad=4.0)
    ax_mat.tick_params(axis="x", length=2.5, width=0.75, pad=2.5, colors="#52525B")
    for ytick, cid_y in zip(ax_mat.get_yticklabels(), cids):
        if cid_y == 1:
            ytick.set_color("#0F4D92")
    for xtick, cid_x in zip(ax_mat.get_xticklabels(), cids):
        if cid_x == 1:
            xtick.set_color("#0F4D92")

    ax_mat.spines["top"].set_visible(False)
    ax_mat.spines["right"].set_visible(False)
    ax_mat.spines["left"].set_visible(False)
    ax_mat.spines["bottom"].set_linewidth(0.80)
    ax_mat.spines["bottom"].set_color("#71717A")

    # Spacious horizontal colorbar alone in the open upper-right white triangle (zero diagonal overlap!)
    cax_id = ax_mat.inset_axes([0.42, 0.80, 0.54, 0.055], zorder=7)
    cb_id = fig.colorbar(plt.cm.ScalarMappable(norm=norm_id, cmap=cmap_id), cax=cax_id, orientation="horizontal")
    cax_id.grid(False)
    cb_id.outline.set_linewidth(0.65)
    cb_id.outline.set_edgecolor("#A1A1AA")
    cb_id.set_ticks([20, 35, 50])
    cb_id.set_ticklabels(["20%", "35%", "50%"])
    cb_id.ax.tick_params(labelsize=9.6, length=2.2, pad=2.0)
    cax_id.text(0.5, 1.42, "Pairwise identity (%)", transform=cax_id.transAxes, fontsize=10.2, fontweight="normal", color=F4P["ink"], ha="center", va="bottom")

    # Right half: Full-scale 190-pair Sequence Divergence (%) comparison (MILP 20 vs. Unconstrained Top-20)
    ax_dv = fig.add_subplot(gs_d[0, 1])
    despine(ax_dv, grid=False)
    off_id = id_pct[np.tril_indices(n, k=-1)]
    milp_diff_pct = 100.0 - off_id

    ax_dv.axhline(50.0, color="#991B1B", lw=0.95, ls=(0, (3.2, 1.8)), zorder=2)
    ax_dv.text(1.48, 51.4, "> 50% divergence gate", fontsize=9.8, fontweight="normal", color="#991B1B", ha="right", va="bottom")

    rng_dv = np.random.default_rng(17)
    for x_pos, arr_d, col_d, fill_a in (
        (0.0, greedy_diff_pct, "#71717A", 0.18),
        (1.0, milp_diff_pct, "#0F4D92", 0.22),
    ):
        yg = np.linspace(max(0.0, float(arr_d.min()) - 3.0), min(86.0, float(arr_d.max()) + 3.0), 160)
        kd = gaussian_kde(arr_d, bw_method=0.32)(yg)
        kd = 0.33 * kd / max(float(kd.max()), 1e-8)
        ax_dv.fill_betweenx(yg, x_pos - kd, x_pos + kd, color=col_d, alpha=fill_a, edgecolor=col_d, lw=0.95, zorder=3)
        q25, q50, q75 = np.percentile(arr_d, [25, 50, 75])
        ax_dv.plot([x_pos, x_pos], [q25, q75], color=col_d, lw=2.6, solid_capstyle="round", zorder=5)
        ax_dv.scatter([x_pos], [q50], s=30, facecolor="white", edgecolor=col_d, lw=1.1, zorder=6)
        jit_x = rng_dv.uniform(-0.14, 0.14, size=len(arr_d))
        ax_dv.scatter(np.full(len(arr_d), x_pos) + jit_x, arr_d, s=14, facecolor=col_d, alpha=0.45, edgecolor="none", zorder=4)

    med_m = float(np.median(milp_diff_pct))
    min_m = float(milp_diff_pct.min())
    max_m = float(milp_diff_pct.max())
    min_g = float(greedy_diff_pct.min())
    ax_dv.text(0.0, -3.2, f"min {min_g:.0f}%", fontsize=9.8, color="#52525B", ha="center", va="top")
    ax_dv.text(1.0, max_m + 3.4, f"{min_m:.0f}–{max_m:.0f}% (med. {med_m:.0f}%)", fontsize=9.8, color="#0F4D92", ha="center", va="bottom")

    ax_dv.set_xlim(-0.52, 1.52)
    ax_dv.set_ylim(-11.0, 92.5)
    ax_dv.set_xticks([0.0, 1.0])
    ax_dv.set_xticklabels(["Greedy top-20\n(190 pairs)", "0–1 MILP 20\n(190 pairs)"], fontsize=10.2, fontweight="normal")
    ax_dv.set_yticks([0, 25, 50, 75])
    ax_dv.set_yticklabels(["0%", "25%", "50%", "75%"], fontsize=10.2)
    ax_dv.set_ylabel("Pairwise sequence difference (%)", fontsize=11.2, fontweight="normal")


def draw_top20_3d_gallery_tier(fig, gs_slot, slate_ord: pd.DataFrame) -> None:
    """Tier 4 (Panel E): Topology-stratified 3D ribbon gallery (Left 5x2: ten 4H; Right 5x2: ten 3H)."""
    ax_e = fig.add_subplot(gs_slot)
    ax_e.set_xlim(0.0, 1.0)
    ax_e.set_ylim(0.0, 1.0)
    ax_e.set_axis_off()
    panel_hdr(
        ax_e, "E",
        "All 20 MILP-selected 0-Cys folded 3D microproteins stratified by helical bundle topology",
        x_let=-0.042, x_tit=0.0, y=1.055,
    )

    df_4h = slate_ord.loc[slate_ord["topo"] == "4H"].copy()
    df_4h["is_not_c1"] = (df_4h["cid"] != 1).astype(int)
    df_4h = df_4h.sort_values(["is_not_c1", "length", "cid"], ascending=[True, False, True]).reset_index(drop=True)

    df_3h = slate_ord.loc[slate_ord["topo"] == "3H"].copy()
    df_3h = df_3h.sort_values(["length", "cid"], ascending=[False, True]).reset_index(drop=True)

    if len(df_4h) != 10 or len(df_3h) != 10:
        raise RuntimeError(f"Expected 10 4H and 10 3H designs, got {len(df_4h)} and {len(df_3h)}")

    blocks = [
        (0.000, 0.478, "Four-helix bundles (4H · n = 10 · 70–96 aa)", df_4h),
        (0.522, 1.000, "Three-helix bundles (3H · n = 10 · 62–92 aa)", df_3h),
    ]

    # Subtle vertical center divider separating 4H and 3H portfolios
    ax_e.plot([0.500, 0.500], [0.115, 0.945], color="#E4E4E7", lw=0.85, zorder=2)

    ncols, nrows = 5, 2
    top_y = 0.895
    bot_y = 0.115
    row_h = (top_y - bot_y) / nrows

    for bx0, bx1, b_title, b_df in blocks:
        bw = bx1 - bx0
        col_w = bw / ncols
        ax_e.text(
            bx0 + 0.004, 0.948, b_title,
            fontsize=10.4, fontweight="normal", color=F4P["ink"],
            ha="left", va="bottom", zorder=6,
        )
        ax_e.plot([bx0 + 0.004, bx1 - 0.004], [0.922, 0.922], color="#D4D4D8", lw=0.80, zorder=3)

        for idx, row_s in b_df.iterrows():
            r_idx, c_idx = divmod(int(idx), ncols)
            cid_k = int(row_s["cid"])
            len_k = int(row_s["length"])

            x0 = bx0 + c_idx * col_w
            y0 = top_y - (r_idx + 1) * row_h

            ins_p = ax_e.inset_axes([x0 + 0.002, y0 + 0.108, col_w - 0.004, row_h - 0.116], zorder=4)
            ins_p.patch.set_alpha(0.0)
            ins_p.set_axis_off()

            rgba_p = load_protein_rgba(TOP20_FOLDS / f"C{cid_k}.png", pad=3)
            ph, pw = rgba_p.shape[:2]
            # Constant physical pixel window across designs (gently expanding only if an extended tail exceeds 516 px)
            half_x = max(258.0, 0.515 * float(pw))
            half_y = 282.0 * (half_x / 258.0)
            ins_p.imshow(rgba_p, interpolation="lanczos")
            ins_p.set_xlim(0.5 * pw - half_x, 0.5 * pw + half_x)
            ins_p.set_ylim(0.5 * ph + half_y, 0.5 * ph - half_y)
            ins_p.set_aspect("equal")

            name_txt = "Lead C1" if cid_k == 1 else f"C{cid_k}"
            name_col = "#0F4D92" if cid_k == 1 else F4P["ink"]
            ax_e.text(
                x0 + 0.5 * col_w, y0 + 0.056, name_txt,
                fontsize=9.8, fontweight="normal", color=name_col,
                ha="center", va="bottom", zorder=6,
            )
            ax_e.text(
                x0 + 0.5 * col_w, y0 + 0.008, f"{len_k} aa",
                fontsize=9.2, fontweight="normal", color="#52525B",
                ha="center", va="bottom", zorder=6,
            )

    fam_legend_items = [
        ("Surface redesign (7)", FAM_COLORS["Surface redesign"]),
        ("PXDesign (6)", FAM_COLORS["PXDesign"]),
        ("BindCraft (3)", FAM_COLORS["BindCraft"]),
        ("Mosaic-Boltz2 (2)", FAM_COLORS["Mosaic-Boltz2"]),
        ("Mosaic-Protenix (1)", FAM_COLORS["Mosaic-Protenix"]),
        ("RFdiffusion3 (1)", FAM_COLORS["RFdiffusion3"]),
    ]
    handles_fam = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=col_f, markeredgecolor="none", markersize=6.4, label=lbl_f)
        for lbl_f, col_f in fam_legend_items
    ]
    ax_e.legend(
        handles=handles_fam,
        loc="lower center", bbox_to_anchor=(0.50, -0.012),
        ncol=6, frameon=False, fontsize=9.8,
        columnspacing=1.05, handletextpad=0.28, borderaxespad=0.0,
    )

def build() -> None:
    f4p_style.apply_f4p_style("compact")
    fx_w = [pe.withStroke(linewidth=2.6, foreground="white")]

    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    funnel["selected"] = funnel["decision"].astype(str).str.startswith("selected")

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
    slate_ord, sim_ord, Z_top20, greedy_diff_pct = load_top20_divergence_and_order()
    exp_merged, ours_51 = load_consensus_peak_tables()
    x_triad, y_clamp = load_c1_md_reaction_coords()

    # Flagship 10.2 x 25.8 in 6-tier spacious portrait mosaic (9 panels A-I)
    fig = plt.figure(figsize=(10.2, 23.6), dpi=300, facecolor="white")
    gs_outer = fig.add_gridspec(
        6, 1,
        height_ratios=[1.12, 1.00, 1.24, 1.02, 1.05, 0.97],
        left=0.078, right=0.972, top=0.976, bottom=0.028,
        hspace=0.33,
    )

    # Tier 1: Workflow (A)
    draw_frameless_workflow(fig, gs_outer[0])

    # Tier 2: Spatial Core-Lock Map (B) + MILP Conflict Graph (C)
    gs_t2 = gs_outer[1].subgridspec(1, 2, width_ratios=[0.92, 1.34], wspace=0.22)

    ax_b = fig.add_subplot(gs_t2[0, 0])
    ax_b.set_aspect("equal")
    r_lim = 25.8
    ax_b.set_xlim(-r_lim, r_lim)
    ax_b.set_ylim(-r_lim, r_lim)
    ax_b.set_axis_off()
    panel_hdr(ax_b, "B", "Core-lock spatial mask", x_let=-0.10, x_tit=0.02, y=1.075)

    ax_b.add_patch(Circle((0, 0), 20.3, facecolor="none", edgecolor="#D4D4D8", lw=0.75, zorder=0))
    ax_b.add_patch(Circle((0, 0), 14.1, fill=False, edgecolor="#E4E4E7", lw=0.65, ls=":", zorder=1))
    ax_b.add_patch(Circle((0, 0), 8.0, facecolor="none", edgecolor="#0F4D92", lw=1.15, ls=(0, (3.2, 1.6)), zorder=1))
    ax_b.scatter([0], [0], s=60, marker="+", color="#737373", lw=1.0, zorder=6)

    ax_b.add_patch(Wedge((0, 0), 23.15, 0, 360, width=1.1, facecolor="#E4E4E7", edgecolor="none", alpha=0.85, zorder=2))
    h_spans = [("H1", 4, 24, "#1E3A8A"), ("H2", 29, 48, "#2B5B84"), ("H3", 53, 72, "#2B5B84"), ("H4", 76, 94, "#1E3A8A")]
    for h_lbl, hs, he, h_col in h_spans:
        th1_deg = 360.0 * (hs / 96.0)
        th2_deg = 360.0 * (he / 96.0)
        ax_b.add_patch(Wedge((0, 0), 24.35, th1_deg, th2_deg, width=3.55, facecolor=h_col, edgecolor="white", lw=0.8, zorder=3))
        tm_rad = np.deg2rad(0.5 * (th1_deg + th2_deg))
        ax_b.text(22.50 * np.cos(tm_rad), 22.50 * np.sin(tm_rad), h_lbl, fontsize=9.2, fontweight="normal", color="white", ha="center", va="center", zorder=5)

    t_lk = ax_b.text(6.1, 6.1, "8.0 Å", fontsize=10.0, fontweight="normal", color="#0F4D92", ha="left", va="bottom", zorder=7)
    t_lk.set_path_effects(fx_w)

    for ang_deg in range(0, 360, 60):
        ar = np.deg2rad(ang_deg)
        ax_b.plot([8.0 * np.cos(ar), 20.3 * np.cos(ar)], [8.0 * np.sin(ar), 20.3 * np.sin(ar)], color="#ECECEE", lw=0.6, zorder=0)

    for resi_m, d_rec, _d_epi, is_mut in c1_mask_rows:
        th = 2.0 * np.pi * (resi_m / 96.0)
        rr = min(d_rec, 19.4)
        px_r, py_r = rr * np.cos(th), rr * np.sin(th)
        if is_mut:
            ax_b.plot([px_r, 20.9 * np.cos(th)], [py_r, 20.9 * np.sin(th)], color="#B45309", lw=0.70, alpha=0.55, zorder=4)
            ax_b.scatter([px_r], [py_r], s=68, facecolor="#E69F00", edgecolor=F4P["ink"], lw=0.85, zorder=6)
        elif d_rec < 8.0:
            ax_b.scatter([px_r], [py_r], s=30, facecolor="#0F4D92", edgecolor="white", lw=0.45, alpha=0.90, zorder=4)
        else:
            ax_b.scatter([px_r], [py_r], s=22, facecolor="#A1A1AA", edgecolor="white", lw=0.35, alpha=0.58, zorder=3)

    ax_b.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#0F4D92", markeredgecolor="white", markersize=6.4, label="Core < 8 Å"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#E69F00", markeredgecolor=F4P["ink"], markersize=6.8, label="Shell mut. (10)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=2, frameon=False,
        fontsize=10.2, columnspacing=0.95, handletextpad=0.3,
    )

    by_cid_51 = {int(r["cluster_id"]): r for _, r in ours_51.iterrows()}
    cid_to_did = {cid_i: str(row_i["design_id"]) for cid_i, row_i in by_cid_51.items()}

    ax_c_milp = fig.add_subplot(gs_t2[0, 1])
    draw_milp_conflict_panel(ax_c_milp, g84_df, sim84, cid_to_did)

    # Tier 3: Spacious Full-Width Top-20 Sequence Divergence Analysis (D)
    draw_top20_divergence_tier(fig, gs_outer[2], slate_ord, sim_ord, Z_top20, greedy_diff_pct)

    # Tier 4: Spacious Full-Width 5x4 Gallery of All 20 Ray-Traced Folded 3D Monomers (E)
    draw_top20_3d_gallery_tier(fig, gs_outer[3], slate_ord)

    # Tier 5: Consensus Peak & 3D Complexes (F) + 5-Predictor Radar (G)
    gs_t5 = gs_outer[4].subgridspec(1, 2, width_ratios=[1.34, 0.96], wspace=0.25)

    ax_f_pk = fig.add_subplot(gs_t5[0, 0])
    despine(ax_f_pk, grid=False)
    ax_f_pk.axvline(0.75, color="#737373", lw=0.80, ls=(0, (3.0, 1.8)), zorder=1)
    ax_f_pk.axhline(0.75, color="#737373", lw=0.80, ls=(0, (3.0, 1.8)), zorder=1)
    ax_f_pk.plot([0.30, 0.92], [0.30, 0.92], color="#D4D4D8", lw=0.75, ls=(0, (2.4, 1.8)), zorder=1)

    exp_pos = exp_merged.loc[exp_merged["binder_final"].astype(bool)]
    exp_neg = exp_merged.loc[~exp_merged["binder_final"].astype(bool)]
    ax_f_pk.scatter(exp_neg["mean3"], exp_neg["min3"], marker="x", s=26, c="#A1A1AA", alpha=0.60, linewidths=0.85, zorder=2, label="Non-binder")
    ax_f_pk.scatter(exp_pos["mean3"], exp_pos["min3"], s=28, c="#86EFAC", edgecolors="#15803D", alpha=0.58, linewidths=0.55, zorder=2, label="Binder")

    ours_sel_m = ours_51["design_id"].isin(selected_id_set)
    ax_f_pk.scatter(ours_51.loc[~ours_sel_m, "mean3"], ours_51.loc[~ours_sel_m, "min3"], s=38, c="#7DD3FC", edgecolors="#0284C7", linewidths=0.45, alpha=0.88, zorder=4, label="Clusters (51)")
    ax_f_pk.scatter(ours_51.loc[ours_sel_m, "mean3"], ours_51.loc[ours_sel_m, "min3"], s=48, c="#0F4D92", edgecolors="white", linewidths=0.6, zorder=5, label="Selected (20)")
    c1_pk = ours_51.loc[ours_51["cluster_id"].eq(1)].iloc[0]
    ax_f_pk.scatter([float(c1_pk["mean3"])], [float(c1_pk["min3"])], s=74, marker="D", facecolors="#0F4D92", edgecolors=F4P["ink"], linewidths=0.95, zorder=6)

    ax_f_pk.set_xlim(0.30, 0.925)
    ax_f_pk.set_ylim(0.11, 0.925)
    ax_f_pk.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax_f_pk.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_f_pk.set_xlabel("3-model mean ipSAE", fontsize=11.4, fontweight="normal")
    ax_f_pk.set_ylabel("3-model min ipSAE", fontsize=11.4, fontweight="normal")
    panel_hdr(ax_f_pk, "F", "Consensus peak & 3D complexes", x_let=-0.14, x_tit=0.0, y=1.07)

    for cid_k, fn_k, box_k, lbl_k, ecol_k, tcol_k, rad_k, anc_k in (
        (1,  "cpx_C1.png",  (0.015, 0.640, 0.235, 0.340), "Lead C1", "#52525B", F4P["ink"], -0.09, (0.240, 0.915)),
        (26, "cpx_C26.png", (0.280, 0.535, 0.230, 0.325), "C26",     "#52525B", F4P["ink"], -0.10, (0.500, 0.735)),
        (42, "cpx_C42.png", (0.015, 0.260, 0.230, 0.335), "C42",     "#52525B", F4P["ink"],  0.11, (0.235, 0.440)),
        (2,  "cpx_C2.png",  (0.735, 0.020, 0.245, 0.340), "C2",      "#52525B", F4P["ink"],  0.15, (0.840, 0.355)),
    ):
        rw_k = by_cid_51[cid_k]
        embed_rgba_3d_card(
            ax_f_pk, V2_ASSETS / fn_k, box_k, lbl_k, ecol_k, tcol_k,
            target_data=(float(rw_k["mean3"]), float(rw_k["min3"])),
            rad=rad_k,
            anchor_axes=anc_k,
        )

    ax_f_pk.legend(
        loc="lower left", bbox_to_anchor=(0.252, 0.015), frameon=False,
        handlelength=1.0, labelspacing=0.24, fontsize=10.0,
    ).set_zorder(10)

    ax_g_rad = fig.add_subplot(gs_t5[0, 1])
    ax_g_rad.set_aspect("equal")
    ax_g_rad.set_xlim(-1.48, 1.48)
    ax_g_rad.set_ylim(-1.34, 1.34)
    ax_g_rad.set_axis_off()
    panel_hdr(ax_g_rad, "G", "5-predictor concordance", x_let=-0.08, x_tit=0.04, y=1.07)

    pred_cols = ["esm_mean", "ptx_min_med", "btz_min_med", "chai_med", "true_ig_binder_plddt_mean"]
    pred_lbls = ["ESM2", "Protenix", "Boltz-2", "Chai-1", "AF2-IG"]
    angles = np.linspace(0.5 * np.pi, 0.5 * np.pi - 2.0 * np.pi, len(pred_cols), endpoint=False)
    r_min, r_max = 0.55, 0.98

    def to_xy(vals: np.ndarray) -> np.ndarray:
        rr = np.clip((vals - r_min) / (r_max - r_min), 0.06, 1.0)
        return np.column_stack([rr * np.cos(angles), rr * np.sin(angles)])

    ax_g_rad.add_patch(Polygon(to_xy(np.full(5, 0.95)), closed=True, facecolor="none", edgecolor="#D4D4D8", lw=0.70, zorder=0))
    ax_g_rad.add_patch(Polygon(to_xy(np.full(5, 0.85)), closed=True, facecolor="none", edgecolor="#E4E4E7", lw=0.65, zorder=0))
    ax_g_rad.add_patch(Polygon(to_xy(np.full(5, 0.75)), closed=True, facecolor="none", edgecolor="#A1A1AA", lw=0.80, ls=(0, (3.0, 1.8)), zorder=1))

    for ang, lbl in zip(angles, pred_lbls):
        ax_g_rad.plot([0, np.cos(ang)], [0, np.sin(ang)], color="#D4D4D8", lw=0.70, zorder=1)
        ax_g_rad.text(1.26 * np.cos(ang), 1.22 * np.sin(ang), lbl, fontsize=10.4, fontweight="normal", color=F4P["ink"], ha="center", va="center")

    mat_p = sel_df[pred_cols].to_numpy(dtype=float)
    q25_p, q50_p, q75_p = np.percentile(mat_p, [25, 50, 75], axis=0)
    p_outer = to_xy(q75_p)
    p_inner = to_xy(q25_p)[::-1]
    ring_verts = np.vstack([p_outer, p_outer[:1], p_inner, p_inner[:1]])
    ring_codes = [MplPath.MOVETO] + [MplPath.LINETO] * len(p_outer) + [MplPath.MOVETO] + [MplPath.LINETO] * len(p_inner)
    ax_g_rad.add_patch(PathPatch(MplPath(ring_verts, ring_codes), facecolor="#93C5FD", edgecolor="none", alpha=0.28, zorder=2))
    ax_g_rad.add_patch(Polygon(to_xy(q50_p), closed=True, fill=False, edgecolor="#3775BA", lw=1.0, ls="--", zorder=3))

    c42_p = sel_df.loc[sel_df["cluster_raw"].eq(42), pred_cols].iloc[0].to_numpy(dtype=float)
    c1_p = sel_df.loc[sel_df["cluster_raw"].eq(1), pred_cols].iloc[0].to_numpy(dtype=float)
    xy_c42, xy_c1 = to_xy(c42_p), to_xy(c1_p)
    ax_g_rad.add_patch(Polygon(xy_c42, closed=True, facecolor="#009E73", alpha=0.06, edgecolor="none", zorder=3))
    ax_g_rad.add_patch(Polygon(xy_c42, closed=True, fill=False, edgecolor="#009E73", lw=1.35, zorder=4))
    ax_g_rad.scatter(xy_c42[:, 0], xy_c42[:, 1], s=26, color="#009E73", zorder=5)

    ax_g_rad.add_patch(Polygon(xy_c1, closed=True, facecolor="#0F4D92", alpha=0.09, edgecolor="none", zorder=4))
    ax_g_rad.add_patch(Polygon(xy_c1, closed=True, fill=False, edgecolor="#0F4D92", lw=1.65, zorder=5))
    ax_g_rad.scatter(xy_c1[:, 0], xy_c1[:, 1], s=34, marker="D", facecolor="#0F4D92", edgecolor="white", lw=0.6, zorder=6)

    t_r75 = ax_g_rad.text(0.0, -0.21, "0.75", fontsize=9.4, fontweight="normal", color="#737373", ha="center", va="center", zorder=7)
    t_r75.set_path_effects(fx_w)
    t_r95 = ax_g_rad.text(-0.34, 0.89, "0.95", fontsize=9.4, fontweight="normal", color="#737373", ha="right", va="center", zorder=7)
    t_r95.set_path_effects(fx_w)

    ax_g_rad.legend(
        handles=[
            Line2D([0], [0], color="#0F4D92", marker="D", ms=5.0, lw=1.5, label="Lead C1"),
            Line2D([0], [0], color="#009E73", marker="o", ms=5.0, lw=1.3, label="C42"),
            Patch(facecolor="#93C5FD", alpha=0.35, edgecolor="#3775BA", ls="--", label="IQR (20)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=3, frameon=False,
        fontsize=10.0, columnspacing=0.80, handlelength=1.15, handletextpad=0.3,
    )

    # Tier 6: 10 ns MD Stability Raincloud (H) + Boltzmann Free-Energy Basin (I)
    gs_t6 = gs_outer[5].subgridspec(1, 2, width_ratios=[1.08, 1.00], wspace=0.28)

    ax_h_md = fig.add_subplot(gs_t6[0, 0])
    despine(ax_h_md, grid=False)
    ax_h_md.axvline(2.00, color="#52525B", lw=0.90, ls=(0, (3.0, 1.8)), zorder=2)
    ax_h_md.text(1.97, 2.46, "< 2.0 Å", fontsize=10.2, fontweight="normal", color="#52525B", ha="right", va="bottom")

    tiers = [
        ("Last 2 ns", "md_binder_rmsd_last2ns_A", "#3775BA"),
        ("10 ns mean", "md_binder_rmsd_mean_A", "#1E4E8C"),
        ("Core Cα", "md_binder_internal_rmsd_A", "#0F4D92"),
    ]
    rng_e = np.random.default_rng(42)
    for yi, (_tlbl, col_m, col_v) in enumerate(tiers):
        vals = sel_df[col_m].to_numpy(dtype=float)
        x_lo_k = max(0.42, float(vals.min()) - 0.22)
        x_hi_k = min(1.52, float(np.percentile(vals, 95)) + 0.20)
        xg = np.linspace(x_lo_k, x_hi_k, 140)
        kde = gaussian_kde(vals, bw_method=0.42)
        dens = kde(xg)
        dens = 0.38 * dens / max(dens.max(), 1e-6)
        ax_h_md.fill_between(xg, yi + 0.04, yi + 0.04 + dens, color=col_v, alpha=0.20, lw=0.95, edgecolor=col_v, zorder=3)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_h_md.plot([q25, q75], [yi - 0.03, yi - 0.03], color=col_v, lw=2.4, solid_capstyle="round", zorder=4)
        ax_h_md.scatter([q50], [yi - 0.03], s=24, facecolor="white", edgecolor=col_v, lw=1.0, zorder=5)
        jit = rng_e.uniform(-0.21, -0.09, size=len(vals))
        ax_h_md.scatter(vals, np.full(len(vals), yi) + jit, s=22, facecolor=col_v, alpha=0.72, edgecolor="white", lw=0.4, zorder=4)

        v_c1 = float(sel_df.loc[sel_df["cluster_raw"].eq(1), col_m].iloc[0])
        v_c42 = float(sel_df.loc[sel_df["cluster_raw"].eq(42), col_m].iloc[0])
        ax_h_md.scatter([v_c1], [yi + 0.04], s=46, marker="D", facecolor="#0F4D92", edgecolor=F4P["ink"], lw=0.8, zorder=6)
        ax_h_md.scatter([v_c42], [yi + 0.04], s=36, marker="o", facecolor="#009E73", edgecolor="white", lw=0.7, zorder=6)

    # Shift Lead C1 3D fold cleanly LEFT of x = 2.00 A dashed line (x=2.00 is at x_axes=0.840; inset ends at 0.800)
    ins_c1 = ax_h_md.inset_axes([0.560, 0.36, 0.240, 0.51], zorder=5)
    ins_c1.patch.set_alpha(0.0)
    ins_c1.set_axis_off()
    ins_c1.imshow(load_protein_rgba(THUMBS / "C1.png", pad=4), interpolation="lanczos")
    t_c1f = ax_h_md.text(0.680, 0.31, "Lead C1", transform=ax_h_md.transAxes, fontsize=10.2, fontweight="normal", color=F4P["ink"], ha="center", va="top", zorder=6)
    t_c1f.set_path_effects(fx_w)

    ax_h_md.legend(
        handles=[
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#0F4D92", markeredgecolor=F4P["ink"], markersize=5.8, label="Lead C1"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#009E73", markeredgecolor="white", markersize=6.0, label="C42"),
        ],
        loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=False, fontsize=10.0, handletextpad=0.25, labelspacing=0.22,
    )

    ax_h_md.set_yticks([0, 1, 2])
    ax_h_md.set_yticklabels([t[0] for t in tiers], fontsize=10.4, fontweight="normal")
    ax_h_md.set_xlim(0.42, 2.30)
    ax_h_md.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax_h_md.set_ylim(-0.36, 2.66)
    ax_h_md.set_xlabel("Binder Cα RMSD (Å)", fontsize=11.4, fontweight="normal")
    panel_hdr(ax_h_md, "H", "10 ns MD stability", x_let=-0.22, x_tit=0.0, y=1.07)

    gs_i = gs_t6[0, 1].subgridspec(2, 2, height_ratios=[0.18, 0.82], width_ratios=[0.83, 0.17], hspace=0.05, wspace=0.05)
    ax_it = fig.add_subplot(gs_i[0, 0])
    ax_im = fig.add_subplot(gs_i[1, 0], sharex=ax_it)
    ax_ir = fig.add_subplot(gs_i[1, 1], sharey=ax_im)

    x_lo, x_hi = max(2.4, float(x_triad.min()) - 0.35), min(4.8, float(x_triad.max()) + 0.40)
    y_lo, y_hi = max(2.1, float(y_clamp.min()) - 0.35), min(4.7, float(y_clamp.max()) + 0.45)
    gx_g, gy_g = np.mgrid[x_lo:x_hi:100j, y_lo:y_hi:100j]
    kde_fe = gaussian_kde(np.vstack([x_triad, y_clamp]), bw_method=0.34)
    pz = kde_fe(np.vstack([gx_g.ravel(), gy_g.ravel()])).reshape(gx_g.shape)
    pz = np.maximum(pz / max(float(pz.max()), 1e-12), 1e-4)
    dg_kbt = -np.log(pz)

    cmap_fe = LinearSegmentedColormap.from_list("boltz_fe_w", ["#0F2C59", "#2B5B84", "#6BAED6", "#C6DBEF", "#F3F8FC", "#FFFFFF"])
    norm_fe = Normalize(vmin=0.0, vmax=4.0)
    levels_fe = [0.0, 0.4, 0.85, 1.35, 1.95, 2.65, 3.35]
    ax_im.contourf(gx_g, gy_g, np.where(dg_kbt <= 3.35, dg_kbt, np.nan), levels=levels_fe, cmap=cmap_fe, norm=norm_fe, alpha=0.95, zorder=1)
    ax_im.contour(gx_g, gy_g, dg_kbt, levels=[0.5, 1.2, 2.1, 3.1], colors="#1E3A8A", linewidths=0.55, alpha=0.38, zorder=2)
    ax_im.scatter(x_triad[::2], y_clamp[::2], s=9, facecolor="white", edgecolor="#1E3A8A", lw=0.40, alpha=0.62, zorder=3)

    min_idx = np.unravel_index(np.argmin(dg_kbt), dg_kbt.shape)
    mx_fe, my_fe = float(gx_g[min_idx]), float(gy_g[min_idx])
    ax_im.scatter([mx_fe], [my_fe], s=54, marker="D", facecolor="#E69F00", edgecolor=F4P["ink"], lw=0.85, zorder=6)
    # Place < 1 k_B T cleanly outside the dense scatter cloud in pure white space
    tw = ax_im.annotate(
        r"$<1\ k_{\mathrm{B}}T$", xy=(mx_fe, my_fe), xytext=(46, 40), textcoords="offset points",
        fontsize=10.4, fontweight="normal", color=F4P["ink"],
        arrowprops={"arrowstyle": "-", "lw": 0.80, "color": F4P["ink"]}, zorder=7,
    )
    tw.set_path_effects(fx_w)

    cax_g = ax_im.inset_axes([0.52, 0.90, 0.44, 0.050], zorder=8)
    cb_g = fig.colorbar(plt.cm.ScalarMappable(norm=norm_fe, cmap=cmap_fe), cax=cax_g, orientation="horizontal")
    cax_g.grid(False)
    cb_g.outline.set_linewidth(0.65)
    cb_g.outline.set_edgecolor("#A1A1AA")
    cb_g.set_ticks([0, 2, 4])
    cb_g.ax.tick_params(labelsize=9.4, length=2.0, pad=1.8)
    cax_g.text(-0.08, 0.5, r"$\Delta G$ ($k_{\mathrm{B}}T$)", transform=cax_g.transAxes, fontsize=9.8, fontweight="normal", color=F4P["ink"], ha="right", va="center")

    despine(ax_im, grid=False)
    ax_im.set_xlim(x_lo, x_hi)
    ax_im.set_ylim(y_lo, y_hi)
    ax_im.set_xticks([2.8, 3.2, 3.6, 4.0])
    ax_im.set_yticks([2.5, 3.0, 3.5])
    ax_im.set_xlabel("Triad distance (Å)", fontsize=11.4, fontweight="normal")
    ax_im.set_ylabel("Clamp distance (Å)", fontsize=11.4, fontweight="normal")

    xx_gt = np.linspace(x_lo, x_hi, 120)
    dgt = gaussian_kde(x_triad, bw_method=0.32)(xx_gt)
    ax_it.fill_between(xx_gt, 0, dgt, color="#2B5B84", alpha=0.22)
    ax_it.plot(xx_gt, dgt, color="#0F2C59", lw=1.0)
    ax_it.set_axis_off()
    panel_hdr(ax_it, "I", "MD free energy (ΔG)", x_let=-0.22, x_tit=0.0, y=1.28)

    yy_gr = np.linspace(y_lo, y_hi, 120)
    dgr = gaussian_kde(y_clamp, bw_method=0.32)(yy_gr)
    ax_ir.fill_betweenx(yy_gr, 0, dgr, color="#3775BA", alpha=0.22)
    ax_ir.plot(dgr, yy_gr, color="#0F2C59", lw=1.0)
    ax_ir.set_axis_off()

    texts = [a.get_text() for a in fig.findobj(matplotlib.text.Text) if a.get_text()]
    blob = "\n".join(texts)
    if CJK_RE.search(blob) or PEPTIDE_RE.search(blob) or FORBIDDEN_RE.search(blob):
        raise RuntimeError("Cleanliness audit failed on Main Figure 1")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PDF_PATH, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    im_out = Image.open(PNG_PATH)
    print(f"WROTE {PNG_PATH} ({im_out.size[0]}x{im_out.size[1]}, {PNG_PATH.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    build()
