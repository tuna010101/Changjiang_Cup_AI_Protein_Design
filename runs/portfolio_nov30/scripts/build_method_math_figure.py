#!/usr/bin/env python3
"""Visual schematic decoding the two mathematical models in Design Methodology.

Panel A illustrates Equation (1): 0-Cys probability-simplex (Delta^18) gradient
relaxation, multi-term structural loss decomposition, and core-locked (< 8.0 A)
two-zone surface redesign on the 3D IL-7Ra complex.

Panel B illustrates Equation (2): 0-1 MILP independent-set portfolio selection
on the authentic 53-candidate sequence-similarity graph G = (P, E_sim), selecting
20 non-redundant leads (< 50% pairwise identity) across generative families.

Zero amino-acid sequences are written or rendered anywhere.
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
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
V2_ASSETS = PORT / "pymol_renders/v2_assets"
THUMBS_DIR = PORT / "pymol_renders/thumbs"
OUT_PNG = ROOT / "docs/figures/method_fig_math_framework.png"
OUT_PDF = ROOT / "docs/figures/method_fig_math_framework.pdf"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
AA_SEQ_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{15,}")

FAM_COLORS = {
    "PXDesign": "#009E73",
    "Mosaic-Boltz2": "#0F4D92",
    "BindCraft": "#7E579A",
    "Surface redesign": "#D97706",
    "Mosaic-Protenix": "#0284C7",
    "RFdiffusion3": "#E11D48",
}


def _crop_rgb(path: Path, pad: int = 6) -> np.ndarray:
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


def _map_family(route: str, origin: str) -> str:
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
    if str(route).startswith("Directed") or str(origin) == "Directed Evo":
        return "Surface redesign"
    return "PXDesign"


def _global_seq_id(a: str, b: str) -> float:
    """Needleman-Wunsch global sequence identity (matches / max(len(a), len(b)))."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    dp = np.zeros((la + 1, lb + 1), dtype=np.int16)
    for i in range(1, la + 1):
        ai = a[i - 1]
        for j in range(1, lb + 1):
            match = dp[i - 1, j - 1] + (2 if ai == b[j - 1] else -1)
            delete = dp[i - 1, j] - 2
            insert = dp[i, j - 1] - 2
            dp[i, j] = max(match, delete, insert)
    # Traceback to count exact matches
    i, j = la, lb
    matches = 0
    while i > 0 and j > 0:
        score = dp[i, j]
        diag = dp[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1)
        if score == diag:
            if a[i - 1] == b[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif score == dp[i - 1, j] - 2:
            i -= 1
        else:
            j -= 1
    return float(matches) / float(max(la, lb))


def load_milp_graph():
    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    seqs: dict[str, str] = {}
    if POOL_FASTA.exists():
        cur_id = None
        chunks: list[str] = []
        for line in POOL_FASTA.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(chunks)
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if cur_id is not None:
            seqs[cur_id] = "".join(chunks)

    nodes = []
    for idx, row in funnel.iterrows():
        did = str(row["design_id"])
        nodes.append(
            {
                "idx": int(idx),
                "id": did,
                "cid": int(row["cluster_raw"]),
                "selected": str(row["decision"]).startswith("selected"),
                "family": _map_family(row["route"], row["origin_family"]),
                "utility": float(row["esm_mean"]),
            }
        )

    edges = []
    n = len(nodes)
    if len(seqs) == n:
        for i in range(n):
            si = seqs[nodes[i]["id"]]
            for j in range(i + 1, n):
                sj = seqs[nodes[j]["id"]]
                if nodes[i]["cid"] == nodes[j]["cid"] or _global_seq_id(si, sj) >= 0.42:
                    edges.append((i, j))
    # Clear sequences from memory immediately
    seqs.clear()
    return nodes, edges


def draw_panel_a(fig, slot) -> None:
    ax = fig.add_subplot(slot)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer soft architectural frame
    frame = FancyBboxPatch(
        (0.008, 0.015), 0.984, 0.895,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        facecolor="#FAFCFF", edgecolor="#CBD5E1", linewidth=1.05, zorder=0,
    )
    ax.add_patch(frame)

    ax.text(0.005, 0.955, "A", fontsize=16.5, fontweight="bold", color=F4P["ink"], ha="left", va="baseline")
    ax.text(0.052, 0.955, "0-Cys Simplex Gradient Design & Core-Locked Redesign", fontsize=12.4, fontweight="bold", color=F4P["ink"], ha="left", va="baseline")

    # --- Sub-zone 1 (Left): Cys-free probability simplex Z in (Delta^18)^L ---
    hm_ax = ax.inset_axes([0.032, 0.255, 0.285, 0.505], zorder=2)
    rng = np.random.default_rng(19)
    n_pos, n_aa = 9, 20
    mat = rng.dirichlet(np.ones(19) * 0.32, size=n_pos)
    # Sharpen select peaks to illustrate simplex annealing -> discrete sequence
    peaks = [0, 8, 13, 2, 16, 7, 10, 8, 15]
    for r_i, pk in enumerate(peaks):
        mat[r_i] = mat[r_i] * 0.28
        mat[r_i, pk] += 0.72
    full_mat = np.zeros((n_pos, n_aa), dtype=float)
    full_mat[:, :19] = mat
    full_mat[:, 19] = np.nan  # Cys column masked

    cmap_hm = LinearSegmentedColormap.from_list("simplex_blues", ["#F8FAFC", "#BAE6FD", "#2563EB", "#0F4D92"])
    cmap_hm.set_bad("#FEE2E2")
    hm_ax.imshow(full_mat, aspect="auto", cmap=cmap_hm, vmin=0.0, vmax=0.82)
    # Hatch/slash over the masked Cys column (col 19)
    hm_ax.add_patch(
        Rectangle((18.5, -0.5), 1.0, n_pos, facecolor="#FEE2E2", edgecolor="#E11D48", linewidth=1.2, hatch="///", zorder=3)
    )
    aa_labels = list("ADEFGHIKLMNPQRSTVWY") + ["C"]
    hm_ax.set_xticks(np.arange(n_aa))
    hm_ax.set_xticklabels(aa_labels, fontsize=6.6, fontweight="bold")
    hm_ax.get_xticklabels()[-1].set_color("#BE123C")
    hm_ax.set_yticks([0, 4, 8])
    hm_ax.set_yticklabels(["1", "i", "L"], fontsize=7.8, fontweight="bold", color="#334155")
    hm_ax.tick_params(length=0, pad=2.0)
    for sp in hm_ax.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.85)

    ax.text(0.174, 0.848, r"Simplex logits  $Z \in (\Delta^{18})^L$", fontsize=9.6, fontweight="bold", color="#0F4D92", ha="center", va="center")
    ax.text(0.174, 0.794, "19 canonical AAs  |  Cys = 0", fontsize=8.3, color="#BE123C", fontweight="bold", ha="center", va="center")

    # Annealing pill below heatmap
    ann_box = FancyBboxPatch(
        (0.035, 0.065), 0.278, 0.115,
        boxstyle="round,pad=0.006,rounding_size=0.020",
        facecolor="white", edgecolor="#94A3B8", linewidth=0.9, zorder=2,
    )
    ax.add_patch(ann_box)
    ax.text(0.174, 0.142, r"Temperature annealing ($\tau \rightarrow 0$)", fontsize=8.3, fontweight="bold", color=F4P["ink"], ha="center", va="center")
    ax.text(0.174, 0.090, r"$Z^{(t)} - \eta\nabla\mathcal{L} \;\rightarrow\; \mathrm{0\text{-}Cys}\;X^*$", fontsize=8.0, color="#475569", ha="center", va="center")

    # --- Sub-zone 2 (Middle): Multi-objective loss cards ---
    loss_cards = [
        (0.640, r"$- w_{\mathrm{ipSAE}} \cdot \mathrm{ipSAE}(\hat{Y})$", "Anchor D1\u2013D2 hotspot triad", "#EFF6FF", "#1D4ED8", "#0F4D92"),
        (0.418, r"$+ w_{\mathrm{pAE}} \cdot \mathrm{iPAE} + \mathcal{L}_{\mathrm{self}}$", "Enforce rigid fold & pose", "#ECFDF5", "#059669", "#065F46"),
        (0.196, r"$+ w_{\mathrm{clash}} \cdot \mathcal{L}_{\mathrm{clash}}(G_{\mathrm{gly}})$", "Clear N-glycans (\u2265 8 \u00c5) & VdW", "#FAF5FF", "#7E579A", "#581C87"),
    ]
    ax.text(0.492, 0.848, r"Differentiable objective $\mathcal{L}_{\mathrm{design}}$", fontsize=9.6, fontweight="bold", color=F4P["ink"], ha="center", va="center")
    for y0_c, eq_txt, desc_txt, bg_c, ed_c, tx_c in loss_cards:
        box = FancyBboxPatch(
            (0.355, y0_c), 0.275, 0.165,
            boxstyle="round,pad=0.006,rounding_size=0.022",
            facecolor=bg_c, edgecolor=ed_c, linewidth=1.05, zorder=3,
        )
        ax.add_patch(box)
        ax.text(0.492, y0_c + 0.112, eq_txt, fontsize=8.7, fontweight="bold", color=tx_c, ha="center", va="center", zorder=4)
        ax.text(0.492, y0_c + 0.048, desc_txt, fontsize=7.9, color="#334155", ha="center", va="center", zorder=4)
        # Arrows connecting simplex <-> loss <-> 3D complex
        ax.add_patch(
            FancyArrowPatch(
                (0.352, y0_c + 0.082), (0.320, y0_c + 0.082),
                arrowstyle="-|>,head_length=0.25,head_width=0.15",
                mutation_scale=8.5, lw=1.15, color=ed_c, zorder=4,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (0.633, y0_c + 0.082), (0.668, y0_c + 0.082),
                arrowstyle="-|>,head_length=0.25,head_width=0.15",
                mutation_scale=8.5, lw=1.15, color=ed_c, zorder=4,
            )
        )

    # --- Sub-zone 3 (Right): 3D Two-Zone Core-Locked Complex ---
    cpx_card = FancyBboxPatch(
        (0.672, 0.065), 0.302, 0.795,
        boxstyle="round,pad=0.006,rounding_size=0.022",
        facecolor="white", edgecolor="#CBD5E1", linewidth=1.0, zorder=2,
    )
    ax.add_patch(cpx_card)
    ax.text(0.823, 0.825, "Two-zone spatial mask", fontsize=9.5, fontweight="bold", color=F4P["ink"], ha="center", va="center", zorder=4)
    if (V2_ASSETS / "fig1_stage2_shell.png").exists():
        ins3 = ax.inset_axes([0.684, 0.195, 0.278, 0.590], zorder=3)
        ins3.imshow(_crop_rgb(V2_ASSETS / "fig1_stage2_shell.png", pad=4), interpolation="lanczos")
        ins3.axis("off")
    ax.text(0.823, 0.145, "Core (< 8.0 \u00c5): frozen (navy)", fontsize=8.2, fontweight="bold", color="#0F4D92", ha="center", va="center", zorder=4)
    ax.text(0.823, 0.095, "Shell (\u2265 8.0 \u00c5): MPNN scrub (gold)", fontsize=8.2, fontweight="bold", color="#B45309", ha="center", va="center", zorder=4)


def draw_panel_b(fig, slot, nodes: list[dict], edges: list[tuple[int, int]]) -> None:
    ax = fig.add_subplot(slot)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    frame = FancyBboxPatch(
        (0.008, 0.015), 0.984, 0.895,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        facecolor="#FAFCFF", edgecolor="#CBD5E1", linewidth=1.05, zorder=0,
    )
    ax.add_patch(frame)

    ax.text(0.005, 0.955, "B", fontsize=16.5, fontweight="bold", color=F4P["ink"], ha="left", va="baseline")
    ax.text(0.052, 0.955, "0\u20131 MILP Diversity-Constrained Portfolio Selection", fontsize=12.4, fontweight="bold", color=F4P["ink"], ha="left", va="baseline")

    # Top formula pills explaining Objective & Constraints
    pills = [
        (0.030, 0.805, 0.295, r"Objective:  $\max \sum u_i x_i$", "5-model ipSAE + 10 ns MD", "#EFF6FF", "#1D4ED8", "#0F4D92"),
        (0.340, 0.805, 0.330, r"Conflict:  $x_i + x_j \leq 1$", r"For $(i, j) \in E_{\mathrm{sim}}$ ($\geq$ 50% ID)", "#FFF1F2", "#E11D48", "#9F1239"),
    ]
    for px0, py0, pw, p_top, p_bot, bg, ed, tc in pills:
        ax.add_patch(
            FancyBboxPatch(
                (px0, py0), pw, 0.085,
                boxstyle="round,pad=0.005,rounding_size=0.018",
                facecolor=bg, edgecolor=ed, linewidth=0.95, zorder=3,
            )
        )
        ax.text(px0 + 0.5 * pw, py0 + 0.057, p_top, fontsize=8.3, fontweight="bold", color=tc, ha="center", va="center", zorder=4)
        ax.text(px0 + 0.5 * pw, py0 + 0.021, p_bot, fontsize=7.6, color="#334155", ha="center", va="center", zorder=4)

    # --- Network layout of the 53 funnel candidates grouped by family ---
    fam_order = list(FAM_COLORS.keys())
    fam_centers = {
        "PXDesign": (0.215, 0.495),
        "Mosaic-Boltz2": (0.495, 0.575),
        "BindCraft": (0.495, 0.315),
        "Surface redesign": (0.295, 0.225),
        "Mosaic-Protenix": (0.135, 0.255),
        "RFdiffusion3": (0.605, 0.445),
    }
    rng = np.random.default_rng(42)
    coords = np.zeros((len(nodes), 2), dtype=float)
    by_fam: dict[str, list[int]] = {f: [] for f in fam_order}
    for nd in nodes:
        by_fam[nd["family"]].append(nd["idx"])

    for fam, idxs in by_fam.items():
        cx, cy = fam_centers[fam]
        m = len(idxs)
        # Sort so selected nodes sit cleanly on outer visible ring
        idxs_sorted = sorted(idxs, key=lambda k: (not nodes[k]["selected"], -nodes[k]["utility"]))
        for rank, idx in enumerate(idxs_sorted):
            if m == 1:
                coords[idx] = [cx, cy]
            elif m <= 8:
                ang = 2.0 * np.pi * rank / m + 0.35
                rad_x, rad_y = 0.068, 0.082
                coords[idx] = [cx + rad_x * np.cos(ang), cy + rad_y * np.sin(ang)]
            else:
                # Two concentric rings for PXDesign (34 nodes)
                if rank < 12:
                    ang = 2.0 * np.pi * rank / 12.0 + 0.15
                    coords[idx] = [cx + 0.115 * np.cos(ang), cy + 0.155 * np.sin(ang)]
                else:
                    rem = m - 12
                    ang = 2.0 * np.pi * (rank - 12) / rem + 0.4
                    r_in = 0.052 + 0.025 * ((rank - 12) % 2)
                    coords[idx] = [cx + r_in * np.cos(ang), cy + (r_in * 1.32) * np.sin(ang)]

    # Draw similarity conflict edges E_sim
    for i, j in edges:
        both_unsel = (not nodes[i]["selected"]) and (not nodes[j]["selected"])
        has_sel = nodes[i]["selected"] or nodes[j]["selected"]
        ax.plot(
            [coords[i, 0], coords[j, 0]],
            [coords[i, 1], coords[j, 1]],
            color="#FDA4AF" if has_sel else "#CBD5E1",
            lw=1.15 if has_sel else 0.85,
            ls=(0, (2.2, 1.5)) if has_sel else "-",
            alpha=0.82,
            zorder=2,
        )

    # Draw pruned nodes (x_i = 0)
    unsel_idx = [nd["idx"] for nd in nodes if not nd["selected"]]
    ax.scatter(
        coords[unsel_idx, 0], coords[unsel_idx, 1],
        s=46, facecolors="white", edgecolors="#94A3B8", linewidths=1.1, zorder=3,
    )

    # Draw MILP selected independent set (x_i = 1, 20 seats)
    c1_xy = None
    c42_xy = None
    c26_xy = None
    for nd in nodes:
        if not nd["selected"]:
            continue
        idx = nd["idx"]
        col = FAM_COLORS[nd["family"]]
        if nd["cid"] == 1:
            c1_xy = (float(coords[idx, 0]), float(coords[idx, 1]))
            ax.scatter([c1_xy[0]], [c1_xy[1]], s=210, marker="*", facecolors=col, edgecolors="#E69F00", linewidths=1.6, zorder=6)
        else:
            if nd["cid"] == 42:
                c42_xy = (float(coords[idx, 0]), float(coords[idx, 1]))
            elif nd["cid"] == 26:
                c26_xy = (float(coords[idx, 0]), float(coords[idx, 1]))
            ax.scatter([coords[idx, 0]], [coords[idx, 1]], s=72, facecolors=col, edgecolors="white", linewidths=0.9, zorder=5)
            ax.scatter([coords[idx, 0]], [coords[idx, 1]], s=72, facecolors="none", edgecolors=F4P["ink"], linewidths=0.55, zorder=5)

    # Family labels near clusters
    fx = [pe.withStroke(linewidth=2.8, foreground="white")]
    fam_lbl_pos = [
        ("PXDesign", 0.215, 0.700),
        ("Mosaic-Boltz2", 0.495, 0.705),
        ("BindCraft", 0.505, 0.195),
        ("Surface redesign", 0.305, 0.105),
    ]
    for fn, lx, ly in fam_lbl_pos:
        t = ax.text(lx, ly, fn, fontsize=8.2, fontweight="bold", color=FAM_COLORS[fn], ha="center", va="center", zorder=6)
        t.set_path_effects(fx)

    # Bottom legend for node states
    ax.scatter([0.055], [0.055], s=65, facecolors="#0F4D92", edgecolors=F4P["ink"], linewidths=0.6, zorder=5)
    ax.text(0.075, 0.055, r"Selected $x_i = 1$ ($n = 20$)", fontsize=8.2, fontweight="bold", color=F4P["ink"], ha="left", va="center")
    ax.scatter([0.335], [0.055], s=46, facecolors="white", edgecolors="#94A3B8", linewidths=1.1, zorder=5)
    ax.text(0.355, 0.055, r"Pruned $x_i = 0$ ($n = 33$)", fontsize=8.2, color="#475569", ha="left", va="center")
    ax.plot([0.575, 0.610], [0.055, 0.055], color="#FB7185", lw=1.3, ls=(0, (2.2, 1.5)), zorder=5)
    ax.text(0.618, 0.055, r"$E_{\mathrm{sim}}$", fontsize=8.2, fontweight="bold", color="#9F1239", ha="left", va="center")

    # --- Right column: 3 selected non-redundant 3D binder scaffolds ---
    scaffolds = [
        (0.560, THUMBS_DIR / "C1.png",  "Lead C1 (L96)", "#0F4D92", c1_xy),
        (0.300, THUMBS_DIR / "C42.png", "C42 (L92)",     "#009E73", c42_xy),
        (0.040, THUMBS_DIR / "C26.png", "C26 (L75)",     "#7E579A", c26_xy),
    ]
    ax.text(0.835, 0.862, "Diverse 3D panel", fontsize=9.4, fontweight="bold", color=F4P["ink"], ha="center", va="center")
    ax.text(0.835, 0.816, r"$\sum y_k \geq M_{\min} \;\;|\;\; \sum x_i = 20$", fontsize=8.0, fontweight="bold", color="#475569", ha="center", va="center")

    for sy0, spath, slbl, scol, target_pt in scaffolds:
        sc_card = FancyBboxPatch(
            (0.700, sy0), 0.270, 0.232,
            boxstyle="round,pad=0.005,rounding_size=0.020",
            facecolor="white", edgecolor=scol, linewidth=1.1, zorder=4,
        )
        ax.add_patch(sc_card)
        if spath.exists():
            ins_s = ax.inset_axes([0.715, sy0 + 0.052, 0.240, 0.170], zorder=5)
            ins_s.imshow(_crop_rgb(spath, pad=4), interpolation="lanczos")
            ins_s.axis("off")
        ax.text(0.835, sy0 + 0.014, slbl, fontsize=8.2, fontweight="bold", color=scol, ha="center", va="bottom", zorder=6)
        if target_pt is not None:
            ax.add_patch(
                FancyArrowPatch(
                    target_pt, (0.696, sy0 + 0.116),
                    connectionstyle="arc3,rad=0.08",
                    arrowstyle="-|>,head_length=0.25,head_width=0.15",
                    mutation_scale=8.5, lw=1.15, color=scol, alpha=0.85,
                    shrinkA=4.0, shrinkB=1.5, zorder=4,
                )
            )


def main() -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["font.family"] = "Lato"
    nodes, edges = load_milp_graph()
    if len(nodes) != 53 or sum(1 for n in nodes if n["selected"]) != 20:
        raise RuntimeError("Unexpected MILP pool counts")

    fig = plt.figure(figsize=(12.8, 5.5), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.04, 1.00],
        left=0.012, right=0.988, top=0.955, bottom=0.025,
        wspace=0.045,
    )
    draw_panel_a(fig, gs[0, 0])
    draw_panel_b(fig, gs[0, 1], nodes, edges)

    # Audit figure text for zero CJK & zero sequence runs >= 15 aa
    for artist in fig.findobj(lambda o: hasattr(o, "get_text")):
        txt = artist.get_text()
        if CJK_RE.search(txt):
            raise RuntimeError(f"CJK found in math figure: {txt}")
        # Strip standard 20-AA axis header check (single letters)
        if AA_SEQ_RE.search(txt):
            raise RuntimeError(f"Amino-acid sequence string leaked in math figure: {txt}")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"WROTE {OUT_PNG} ({OUT_PNG.stat().st_size} bytes, {len(edges)} conflict edges)")
    print(f"WROTE {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
