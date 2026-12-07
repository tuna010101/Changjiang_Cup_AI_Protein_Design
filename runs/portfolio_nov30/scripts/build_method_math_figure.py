#!/usr/bin/env python3
"""Six-panel empirical & structural illustration of the mathematical models.

Designed in strict Nature Methods / Science empirical style (pure white canvas,
despined quantitative axes, real project trajectories/matrices, unframed 3D
molecular renders, zero synthetic cartoon flowcharts or pastel boxes).

Panels:
  A: Simplex-APGM objective L(P_19) vs. inter-chain PAE across 220 real trajectories
  B: Empirical 20-AA composition in frozen core (< 8 A) vs. outer shell (>= 8 A), Cys = 0%
  C: Per-residue epitope clearance d_min(i, T) along Lead C1 (96 aa) + 3D two-zone render
  D: Authentic 53 x 53 pairwise global sequence-identity matrix & E_sim (>= 0.50) blocks
  E: Pairwise identity distribution (190 pairs) & family diversity: Greedy vs. 0-1 MILP
  F: Unframed Studio-PyMOL 3D complex topologies of diverse MILP-selected leads

Zero amino-acid sequences are written or rendered anywhere.
"""

from __future__ import annotations

import json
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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style
from f4p_style import F4P

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
FUNNEL_TSV = PORT / "funnel_report.tsv"
POOL_FASTA = PORT / "p1_pool_53.fasta"
MD_INP = PORT / "p1_md_openmm/inputs"
V2_ASSETS = PORT / "pymol_renders/v2_assets"
OUT_PNG = ROOT / "docs/figures/method_fig_math_framework.png"
OUT_PDF = ROOT / "docs/figures/method_fig_math_framework.pdf"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
AA_SEQ_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{15,}")
FORBIDDEN = ("5090", "grok", "astra", "codex", "cursor", "venusg", "netsolp", "matwings", "asterfire", "subagent", "gpu")

AA20 = list("LAVIFYWMGPSTNQDEKRHC")  # Grouped: hydrophobic -> polar -> charged -> Cys
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
EPI_RESI = {31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193}
MUT_C1 = {1, 3, 30, 31, 34, 38, 46, 56, 57, 75}


def despine(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"], labelsize=9.2)
    if grid:
        ax.grid(True, color="#E2E8F0", alpha=0.55, linewidth=0.65, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def panel_hdr(ax, letter: str, title: str, x_let: float = -0.145, x_tit: float = 0.0, y: float = 1.065) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.0, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=10,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=11.6, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=10,
    )


def crop_rgb(path: Path, pad: int = 6) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    mask = np.any(arr < 248, axis=2)
    if not mask.any():
        return arr
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def load_mosaic_trajectories() -> pd.DataFrame:
    rows = []
    for folder in ("gen_mosaic_boltz2", "gen_mosaic_boltz2_champ", "gen_mosaic_boltz2_wide", "gen_mosaic_protenix"):
        p = ROOT / "runs" / folder / "designs.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(
                {
                    "design_id": str(obj["design_id"]),
                    "engine": str(obj["engine"]),
                    "loss": float(obj["final_loss"]),
                    "ipae": float(obj["gen_pae_inter"]),
                    "ipsae": float(obj["gen_ipsae_max"]),
                    "iptm": float(obj["gen_iptm"]),
                    "n_cys": int(obj["n_cys"]),
                }
            )
    df = pd.DataFrame(rows)
    if len(df) < 100 or int(df["n_cys"].sum()) != 0:
        raise RuntimeError("Mosaic simplex records missing or non-zero Cys encountered")
    return df


def parse_pdb_heavy(pdb_path: Path):
    rec_xyz = []
    epi_xyz = []
    bin_by_res: dict[int, tuple[str, list[list[float]]]] = {}
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if elem == "H":
                continue
            chain = line[21]
            resi = int(line[22:26])
            resn = line[17:20].strip()
            coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if chain == "A":
                rec_xyz.append(coord)
                if resi in EPI_RESI:
                    epi_xyz.append(coord)
            elif chain == "B":
                aa1 = AA3_TO_1.get(resn, "X")
                bin_by_res.setdefault(resi, (aa1, []))[1].append(coord)
    return np.asarray(rec_xyz, dtype=float), np.asarray(epi_xyz, dtype=float), bin_by_res


def compute_core_shell_stats(selected_ids: list[str]):
    core_counts = {aa: 0 for aa in AA20}
    shell_counts = {aa: 0 for aa in AA20}
    c1_profile = []

    for did in selected_ids:
        pdb_path = MD_INP / f"{did}.pdb"
        if not pdb_path.exists():
            continue
        rec_xyz, epi_xyz, bin_by_res = parse_pdb_heavy(pdb_path)
        for resi in sorted(bin_by_res):
            aa1, coords = bin_by_res[resi]
            b_arr = np.asarray(coords, dtype=float)
            d_rec = float(np.linalg.norm(b_arr[:, None, :] - rec_xyz[None, :, :], axis=2).min())
            d_epi = float(np.linalg.norm(b_arr[:, None, :] - epi_xyz[None, :, :], axis=2).min())
            if aa1 in core_counts:
                if d_rec < 8.0:
                    core_counts[aa1] += 1
                else:
                    shell_counts[aa1] += 1
            if did == "boltz2_core_L96_b011_r0__mpnn_surf_6":
                c1_profile.append((resi, d_rec, d_epi, resi in MUT_C1))

    n_core = max(1, sum(core_counts.values()))
    n_shell = max(1, sum(shell_counts.values()))
    core_pct = np.array([100.0 * core_counts[a] / n_core for a in AA20])
    shell_pct = np.array([100.0 * shell_counts[a] / n_shell for a in AA20])
    if core_counts["C"] != 0 or shell_counts["C"] != 0:
        raise RuntimeError("Unexpected Cys found in 0-Cys portfolio")
    return core_pct, shell_pct, n_core, n_shell, c1_profile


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


def compute_milp_matrix():
    funnel = pd.read_csv(FUNNEL_TSV, sep="\t").copy()
    funnel["family"] = [map_family(r, o) for r, o in zip(funnel["route"], funnel["origin_family"])]
    funnel["selected"] = funnel["decision"].astype(str).str.startswith("selected")
    funnel["consensus"] = (
        0.35 * funnel["esm_mean"].astype(float)
        + 0.25 * funnel["ptx_min_med"].astype(float)
        + 0.25 * funnel["btz_min_med"].astype(float)
        + 0.15 * funnel["chai_med"].astype(float)
    )

    fam_rank = {
        "PXDesign": 0, "Mosaic-Boltz2": 1, "Surface redesign": 2,
        "BindCraft": 3, "Mosaic-Protenix": 4, "RFdiffusion3": 5,
    }
    funnel["fam_ord"] = funnel["family"].map(fam_rank)
    funnel = funnel.sort_values(["fam_ord", "cluster_raw", "consensus"], ascending=[True, True, False]).reset_index(drop=True)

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

    n = len(funnel)
    sim = np.eye(n, dtype=float)
    ids = funnel["design_id"].astype(str).tolist()
    for i in range(n):
        for j in range(i + 1, n):
            val = global_seq_id(seqs[ids[i]], seqs[ids[j]])
            sim[i, j] = sim[j, i] = val
    seqs.clear()
    return funnel, sim


def main() -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["font.family"] = "Lato"

    mosaic_df = load_mosaic_trajectories()
    funnel, sim = compute_milp_matrix()
    selected_ids = funnel.loc[funnel["selected"], "design_id"].astype(str).tolist()
    core_pct, shell_pct, n_core, n_shell, c1_prof = compute_core_shell_stats(selected_ids)

    fig = plt.figure(figsize=(15.6, 9.4), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[1.05, 1.08, 1.08],
        height_ratios=[1.0, 1.02],
        left=0.055, right=0.982, top=0.935, bottom=0.072,
        wspace=0.28, hspace=0.36,
    )

    # ==================================================================
    # Panel A: Simplex-APGM objective L(P_19) vs. inter-chain PAE (n=220)
    # ==================================================================
    gs_a = gs[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.06)
    ax_a = fig.add_subplot(gs_a[0, 0])
    cax_a = fig.add_subplot(gs_a[0, 1])
    despine(ax_a, grid=True)

    cmap_a = LinearSegmentedColormap.from_list("ipsae_viridis_blue", ["#CBD5E1", "#60A5FA", "#1D4ED8", "#0B2545"])
    norm_a = Normalize(vmin=0.45, vmax=0.92)
    sc_a = ax_a.scatter(
        mosaic_df["loss"], mosaic_df["ipae"],
        c=mosaic_df["ipsae"], cmap=cmap_a, norm=norm_a,
        s=34, alpha=0.88, edgecolors="white", linewidths=0.45, zorder=3,
    )
    c1_par = mosaic_df.loc[mosaic_df["design_id"] == "boltz2_core_L96_b011_r0"]
    if len(c1_par):
        r0 = c1_par.iloc[0]
        ax_a.scatter([r0["loss"]], [r0["ipae"]], s=180, marker="*", facecolors="#0F4D92", edgecolors="#E69F00", linewidths=1.5, zorder=6)
        lbl_c1 = ax_a.annotate(
            "Lead C1 scaffold",
            xy=(float(r0["loss"]), float(r0["ipae"])),
            xytext=(14, -12), textcoords="offset points",
            fontsize=8.8, fontweight="bold", color="#0F4D92",
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#0F4D92"}, zorder=7,
        )
        lbl_c1.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])

    # Smooth binned trend curve
    bins_l = np.percentile(mosaic_df["loss"], np.linspace(4, 96, 9))
    bx, by = [], []
    for k in range(len(bins_l) - 1):
        sub = mosaic_df[(mosaic_df["loss"] >= bins_l[k]) & (mosaic_df["loss"] <= bins_l[k + 1])]
        if len(sub) >= 4:
            bx.append(float(sub["loss"].median()))
            by.append(float(sub["ipae"].median()))
    ax_a.plot(bx, by, color="#0F4D92", lw=1.75, ls=(0, (3.2, 1.6)), zorder=4)
    ax_a.axhline(5.0, color="#009E73", lw=0.95, ls=":", zorder=2)
    ax_a.text(float(mosaic_df["loss"].max()) * 0.98, 5.25, "iPAE = 5.0 Å", fontsize=8.4, fontweight="bold", color="#047857", ha="right", va="bottom")
    ax_a.text(0.03, 0.95, r"$\Delta^{18}$ simplex APGM ($n = 220$, Cys = 0)", transform=ax_a.transAxes, fontsize=8.6, fontweight="bold", color="#334155", ha="left", va="top")

    ax_a.set_xlabel(r"Composite simplex loss $\mathcal{L}(\mathbf{P}_{19})$", fontsize=10.4)
    ax_a.set_ylabel("Predicted inter-chain PAE (Å)", fontsize=10.4)
    panel_hdr(ax_a, "A", "Simplex loss minimization", x_let=-0.16, x_tit=0.0)

    cb_a = fig.colorbar(sc_a, cax=cax_a)
    cax_a.grid(False)
    cb_a.outline.set_linewidth(0.75)
    cb_a.outline.set_edgecolor("#94A3B8")
    cb_a.ax.tick_params(labelsize=8.3, length=2.4, width=0.8)
    cb_a.set_label("ipSAE", fontsize=9.5)

    # ==================================================================
    # Panel B: 20-AA composition in Frozen Core (< 8 A) vs Shell (>= 8 A)
    # ==================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, grid=True)
    ax_b.xaxis.grid(False)

    x_aa = np.arange(len(AA20))
    w_bar = 0.38
    ax_b.bar(x_aa - 0.5 * w_bar, core_pct, width=w_bar, color="#0F4D92", edgecolor="none", label=f"Core < 8 Å (n = {n_core})")
    ax_b.bar(x_aa + 0.5 * w_bar, shell_pct, width=w_bar, color="#56B4E9", edgecolor="none", label=f"Shell ≥ 8 Å (n = {n_shell})")

    # Highlight Cys = 0% exclusion at index 19
    cys_idx = AA20.index("C")
    ax_b.axvspan(cys_idx - 0.48, cys_idx + 0.48, color="#FFF1F2", zorder=0)
    ax_b.axvline(cys_idx, color="#E11D48", lw=1.1, ls=(0, (2.4, 1.6)), zorder=3)
    ax_b.text(cys_idx - 0.15, max(core_pct.max(), shell_pct.max()) * 0.84, "Cys = 0%", rotation=90, fontsize=8.6, fontweight="bold", color="#BE123C", ha="right", va="top")

    ax_b.set_xticks(x_aa)
    ax_b.set_xticklabels(AA20, fontsize=8.5, fontweight="bold")
    ax_b.get_xticklabels()[cys_idx].set_color("#BE123C")
    ax_b.set_xlim(-0.7, len(AA20) - 0.2)
    ax_b.set_ylim(0, max(core_pct.max(), shell_pct.max()) * 1.18)
    ax_b.set_xlabel(r"Amino acid on $\Delta^{18}$ simplex (grouped by chemistry)", fontsize=10.4)
    ax_b.set_ylabel("Residue frequency (%)", fontsize=10.4)
    ax_b.legend(loc="upper left", frameon=False, fontsize=8.6, handlelength=1.1)
    panel_hdr(ax_b, "B", "Two-zone amino-acid partitioning", x_let=-0.145, x_tit=0.0)

    # ==================================================================
    # Panel C: Spatial core-lock mask along Lead C1 + unframed 3D render
    # ==================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c, grid=True)

    res_i = np.array([r[0] for r in c1_prof])
    d_epi = np.array([r[2] for r in c1_prof])
    is_mut = np.array([r[3] for r in c1_prof])

    ax_c.axhspan(0.0, 8.0, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_c.axhline(8.0, color="#0F4D92", lw=1.15, ls=(0, (3.2, 1.6)), zorder=2)
    ax_c.plot(res_i, d_epi, color="#64748B", lw=1.25, zorder=3)
    core_mask = d_epi < 8.0
    ax_c.scatter(res_i[core_mask], d_epi[core_mask], s=20, color="#0F4D92", zorder=4, label="Frozen core (< 8 Å)")
    ax_c.scatter(res_i[~core_mask & ~is_mut], d_epi[~core_mask & ~is_mut], s=16, color="#94A3B8", zorder=4)
    ax_c.scatter(res_i[is_mut], d_epi[is_mut], s=54, color="#E69F00", edgecolors=F4P["ink"], linewidths=0.7, zorder=6, label="Edited shell (10 sites)")

    ax_c.text(46.0, 1.85, "Core locked (< 8.0 Å)", fontsize=8.5, fontweight="bold", color="#0F4D92", ha="center", va="center")
    ax_c.set_xlim(0, 98)
    ax_c.set_ylim(0.8, 34.5)
    ax_c.set_xlabel("Lead C1 residue index (1–96)", fontsize=10.4)
    ax_c.set_ylabel("Min distance to epitope (Å)", fontsize=10.4)
    ax_c.legend(loc="upper left", frameon=False, fontsize=8.3, handletextpad=0.3)
    panel_hdr(ax_c, "C", "Spatial core-lock mask (< 8.0 Å)", x_let=-0.145, x_tit=0.0)

    # Unframed 3D two-zone structure inset in upper-right high-distance open bay
    if (V2_ASSETS / "fig1_stage2_shell.png").exists():
        ins_c = ax_c.inset_axes([0.56, 0.45, 0.43, 0.53], zorder=5)
        ins_c.imshow(crop_rgb(V2_ASSETS / "fig1_stage2_shell.png", pad=4), interpolation="lanczos")
        ins_c.axis("off")

    # ==================================================================
    # Panel D: Authentic 53 x 53 pairwise sequence-identity matrix
    # ==================================================================
    gs_d = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.06)
    ax_d = fig.add_subplot(gs_d[0, 0])
    cax_d = fig.add_subplot(gs_d[0, 1])

    cmap_d = LinearSegmentedColormap.from_list("seq_sim", ["#F8FAFC", "#DBEAFE", "#60A5FA", "#1D4ED8", "#B91C1C"])
    im_d = ax_d.imshow(sim, cmap=cmap_d, vmin=0.12, vmax=1.00, aspect="auto", interpolation="nearest")

    # Highlight off-diagonal conflict pairs >= 0.50 (E_sim)
    n_pool = len(funnel)
    sel_flags = funnel["selected"].to_numpy()
    sel_indices = np.flatnonzero(sel_flags)
    # Mark selected 20 along top & right margin with crisp navy triangles/ticks
    ax_d.scatter(sel_indices, np.full_like(sel_indices, -1.3, dtype=float), marker="v", s=18, color="#0F4D92", clip_on=False, zorder=6)

    # Family block dividers
    fams = funnel["family"].tolist()
    for i in range(1, n_pool):
        if fams[i] != fams[i - 1]:
            ax_d.axhline(i - 0.5, color="white", lw=0.9, alpha=0.9)
            ax_d.axvline(i - 0.5, color="white", lw=0.9, alpha=0.9)

    ax_d.set_xlim(-0.5, n_pool - 0.5)
    ax_d.set_ylim(n_pool - 0.5, -0.5)
    ax_d.set_xticks([0, 17, 34, 52])
    ax_d.set_xticklabels(["1", "18", "35", "53"], fontsize=8.8)
    ax_d.set_yticks([0, 17, 34, 52])
    ax_d.set_yticklabels(["1", "18", "35", "53"], fontsize=8.8)
    ax_d.set_xlabel("Candidate index in pool P (n = 53)", fontsize=10.4)
    ax_d.set_ylabel("Candidate index in pool P", fontsize=10.4)
    ax_d.text(0.03, 0.05, r"$\blacktriangledown$ MILP $x_i = 1$ ($n = 20$)", transform=ax_d.transAxes, fontsize=8.3, fontweight="bold", color="#0F4D92", bbox=dict(boxstyle="round,pad=0.15", facecolor=(1, 1, 1, 0.86), edgecolor="none"))
    panel_hdr(ax_d, "D", r"Similarity matrix & $E_{\mathrm{sim}}$ blocks", x_let=-0.16, x_tit=0.0)

    cb_d = fig.colorbar(im_d, cax=cax_d)
    cax_d.grid(False)
    cb_d.outline.set_linewidth(0.75)
    cb_d.outline.set_edgecolor("#94A3B8")
    cb_d.ax.tick_params(labelsize=8.3, length=2.4, width=0.8)
    cb_d.set_label("Global sequence identity", fontsize=9.5)

    # ==================================================================
    # Panel E: Pairwise identity CDF & family coverage (Greedy vs MILP)
    # ==================================================================
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e, grid=True)

    # Greedy top-20 on the 84-design 4-model consensus pool (before E_sim cluster pruning)
    v4_cons = pd.read_csv(
        ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv",
        usecols=["design_id", "sequence", "esmfold2_ipsae", "v4_ptx_min", "v4_btz_min", "v4_chai1_iptm_final", "pass_strict_clean_4m", "route"],
    )
    v4_84 = v4_cons.loc[v4_cons["pass_strict_clean_4m"].astype(str).str.lower().isin(["true", "1"])].copy()
    v4_84["score"] = (
        0.35 * v4_84["esmfold2_ipsae"].astype(float)
        + 0.25 * v4_84["v4_ptx_min"].astype(float)
        + 0.25 * v4_84["v4_btz_min"].astype(float)
        + 0.15 * v4_84["v4_chai1_iptm_final"].astype(float)
    )
    v4_top20 = v4_84.nlargest(20, "score")
    g_seqs = v4_top20["sequence"].astype(str).tolist()
    g_list = []
    for ai in range(len(g_seqs)):
        for bi in range(ai + 1, len(g_seqs)):
            g_list.append(global_seq_id(g_seqs[ai], g_seqs[bi]))
    g_seqs.clear()
    del v4_cons, v4_top20
    g_pairs = np.sort(np.asarray(g_list, dtype=float))

    milp_idx = sel_indices
    m_list = []
    for a_i in range(len(milp_idx)):
        for b_i in range(a_i + 1, len(milp_idx)):
            m_list.append(sim[milp_idx[a_i], milp_idx[b_i]])
    m_pairs = np.sort(np.asarray(m_list, dtype=float))
    cdf_y = np.arange(1, len(m_pairs) + 1) / float(len(m_pairs))

    ax_e.axvspan(0.50, 1.00, color="#FFF1F2", alpha=0.75, zorder=0)
    ax_e.axvline(0.50, color="#E11D48", lw=1.2, ls=(0, (3.2, 1.6)), zorder=2)
    ax_e.step(g_pairs, cdf_y, where="post", color="#64748B", lw=1.8, ls="--", label=f"Greedy top-20 (max {g_pairs.max():.2f})", zorder=3)
    ax_e.step(m_pairs, cdf_y, where="post", color="#0F4D92", lw=2.3, label=f"0–1 MILP panel (max {m_pairs.max():.2f})", zorder=4)

    ax_e.text(0.52, 0.22, r"$x_i + x_j \leq 1$" + "\n" + r"($\mathrm{SeqID} \geq 0.50$)", fontsize=8.6, fontweight="bold", color="#BE123C", ha="left", va="center")

    # Compact inset bar comparing Generative Family Coverage (sum y_k)
    g_fams = int(v4_84.nlargest(20, "score")["route"].map(lambda r: map_family(r, "")).nunique())
    m_fams = int(funnel.loc[milp_idx, "family"].nunique())
    ins_e = ax_e.inset_axes([0.56, 0.46, 0.40, 0.40], zorder=5)
    ins_e.patch.set_alpha(0.90)
    despine(ins_e, grid=False)
    ins_e.bar([0, 1], [g_fams, m_fams], width=0.52, color=["#94A3B8", "#0F4D92"])
    for xi, val in enumerate([g_fams, m_fams]):
        ins_e.text(xi, val + 0.18, str(val), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=F4P["ink"])
    ins_e.set_xticks([0, 1])
    ins_e.set_xticklabels(["Greedy", "MILP"], fontsize=8.2, fontweight="bold")
    ins_e.set_ylim(0, 7.2)
    ins_e.set_yticks([0, 3, 6])
    ins_e.set_title(r"Families ($\sum y_k$)", fontsize=8.4, fontweight="bold", pad=3)

    ax_e.set_xlim(0.10, 0.96)
    ax_e.set_ylim(0.0, 1.05)
    ax_e.set_xlabel("Pairwise sequence identity across 190 pairs", fontsize=10.4)
    ax_e.set_ylabel("Empirical cumulative fraction", fontsize=10.4)
    ax_e.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), frameon=False, fontsize=8.4)
    panel_hdr(ax_e, "E", "MILP vs. unconstrained greedy selection", x_let=-0.145, x_tit=0.0)

    # ==================================================================
    # Panel F: Unframed 2x2 Studio-PyMOL 3D complexes on pure white
    # ==================================================================
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.set_axis_off()
    panel_hdr(ax_f, "F", "Selected non-redundant 3D complexes", x_let=-0.08, x_tit=0.04)

    sub_f = gs[1, 2].subgridspec(2, 2, wspace=0.04, hspace=0.14)
    quartet = [
        ("cpx_C1.png",  "Lead C1 · L96 (Boltz-2)", "#0F4D92"),
        ("cpx_C42.png", "C42 · L92 (PXDesign)",    "#009E73"),
        ("cpx_C26.png", "C26 · L75 (BindCraft)",   "#7E579A"),
        ("cpx_C2.png",  "C2 · L80 (Surgical)",     "#B45309"),
    ]
    for idx_q, (fn, cap, col_q) in enumerate(quartet):
        r_q, c_q = divmod(idx_q, 2)
        ax_q = fig.add_subplot(sub_f[r_q, c_q])
        ax_q.set_axis_off()
        p_img = V2_ASSETS / fn
        if p_img.exists():
            ax_q.imshow(crop_rgb(p_img, pad=6), interpolation="lanczos")
        ax_q.text(
            0.50, -0.03, cap,
            transform=ax_q.transAxes, fontsize=8.6, fontweight="bold",
            color=col_q, ha="center", va="top", clip_on=False,
        )

    # Strict cleanliness audit
    for artist in fig.findobj(lambda o: hasattr(o, "get_text")):
        txt = artist.get_text()
        if CJK_RE.search(txt):
            raise RuntimeError(f"CJK found: {txt}")
        if AA_SEQ_RE.search(txt):
            raise RuntimeError(f"Sequence run leaked: {txt}")
        low = txt.lower()
        for tok in FORBIDDEN:
            if tok in low:
                raise RuntimeError(f"Forbidden token {tok} in {txt}")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PDF, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"WROTE {OUT_PNG} ({OUT_PNG.stat().st_size} bytes) | MILP max_sim={m_pairs.max():.3f} vs Greedy={g_pairs.max():.3f}")


if __name__ == "__main__":
    main()
