#!/usr/bin/env python3
"""Build Main Fig 5 / Exclusion Analysis Figure explaining why high-scoring candidates did not enter Top-20."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import f4p_style

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
V4_CSV = ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv"
FUNNEL_TSV = PORT / "funnel_report.tsv"
SLATE_TSV = PORT / "slate_proposal_20.tsv"
OUT_PNG = ROOT / "docs/figures/main_fig4_exclusion_analysis.png"
OUT_PDF = ROOT / "docs/figures/main_fig4_exclusion_analysis.pdf"

INK = "#18181B"


def despine(ax, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#27272A")
    ax.spines["bottom"].set_color("#27272A")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=INK, width=0.80, length=3.2, labelsize=9.8)
    if grid:
        ax.grid(True, alpha=0.22, lw=0.5, color="#CBD5E1")
    else:
        ax.grid(False)


def panel_hdr(ax, letter: str, title: str, x_let: float = -0.15, x_tit: float = 0.0, y: float = 1.07) -> None:
    ax.text(x_let, y, letter, transform=ax.transAxes, fontsize=16.5, fontweight="bold", color=INK, ha="left", va="baseline", clip_on=False)
    ax.text(x_tit, y, title, transform=ax.transAxes, fontsize=11.8, fontweight="normal", color="#262626", ha="left", va="baseline", clip_on=False)


def main() -> None:
    f4p_style.apply_f4p_style("compact")
    fx_w = [pe.withStroke(linewidth=2.4, foreground="white")]

    v4 = pd.read_csv(V4_CSV)
    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    slate = pd.read_csv(SLATE_TSV, sep="\t")
    sel_ids = set(slate["design_id"].astype(str))

    hi = v4[v4["esmfold2_ipsae"] >= 0.80].copy()
    hi["in_top20"] = hi["design_id"].astype(str).isin(sel_ids)
    hi["orth_min"] = np.minimum(hi["v4_ptx_min"].astype(float), hi["v4_btz_min"].astype(float))
    hi["chai"] = hi["v4_chai1_iptm_final"].astype(float)

    cats = []
    for _, r in hi.iterrows():
        if r["in_top20"]:
            cats.append("Selected (Top-20)")
        else:
            pass4 = str(r.get("pass_strict_clean_4m", "")).lower() in ("true", "1")
            ptx = float(r.get("v4_ptx_min", 0) or 0)
            btz = float(r.get("v4_btz_min", 0) or 0)
            ch = float(r.get("v4_chai1_iptm_final", 0) or 0)
            if not pass4:
                if ch < 0.60 and ptx >= 0.75 and btz >= 0.75:
                    cats.append("Chai-1 < 0.60 only")
                elif (ptx < 0.75 or btz < 0.75) and ch >= 0.60:
                    cats.append("Protenix / Boltz-2 < 0.75")
                elif ptx < 0.75 or btz < 0.75 or ch < 0.60:
                    cats.append("Multi-predictor < floor")
                else:
                    cats.append("Chemical / glycan gate")
            else:
                cats.append("0–1 MILP diversity / quota")
    hi["cat"] = cats
    excl = hi[~hi["in_top20"]].copy()

    fig = plt.figure(figsize=(10.4, 9.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.08], height_ratios=[1.00, 1.05], left=0.095, right=0.975, top=0.930, bottom=0.070, wspace=0.32, hspace=0.40)

    # ------------------------------------------------------------------
    # Panel A: Primary exclusion gate breakdown (n = 258 with ESM2 >= 0.80)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    order_a = [
        ("Protenix / Boltz-2 < 0.75", "#3B72B0"),
        ("Multi-predictor < floor", "#94A3B8"),
        ("0–1 MILP diversity / quota", "#C57B2A"),
        ("Chai-1 < 0.60 only", "#6E4C94"),
        ("Chemical / glycan gate", "#B64336"),
    ]
    counts_a = [int((excl["cat"] == k).sum()) for k, _ in order_a]
    tot_ex = len(excl)
    ys_a = np.arange(len(order_a))[::-1]
    ax_a.barh(ys_a, counts_a, height=0.60, color=[c for _, c in order_a], edgecolor="white", lw=0.7, zorder=3)
    for yv, cnt in zip(ys_a, counts_a):
        pct = 100.0 * cnt / tot_ex
        ax_a.text(cnt + 2.2, yv, f"{cnt} ({pct:.1f}%)", fontsize=9.4, color=INK, ha="left", va="center")
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels([k for k, _ in order_a], fontsize=9.6)
    ax_a.set_xlim(0, max(counts_a) * 1.32)
    ax_a.set_xlabel("Excluded designs (ESMFold2 ipSAE ≥ 0.80, n = 258)", fontsize=10.4)
    despine(ax_a, grid=False)
    panel_hdr(ax_a, "A", "Primary exclusion gates", x_let=-0.38, x_tit=0.0, y=1.08)

    # ------------------------------------------------------------------
    # Panel B: Orthogonal floor vs Chai-1 for all 271 designs with ESM2 >= 0.80
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axvspan(0.75, 0.90, ymin=(0.60 - 0.15) / (0.86 - 0.15), ymax=1.0, facecolor="#EFF6FF", alpha=0.60, zorder=0)
    ax_b.axvline(0.75, color="#52525B", lw=0.90, ls="--", zorder=2)
    ax_b.axhline(0.60, color="#52525B", lw=0.90, ls="--", zorder=2)

    style_b = [
        ("Multi-predictor < floor", "#CBD5E1", "o", 20, 0.72, 2),
        ("Protenix / Boltz-2 < 0.75", "#7AA6D2", "o", 22, 0.75, 3),
        ("Chai-1 < 0.60 only", "#8E72B5", "o", 24, 0.80, 3),
        ("Chemical / glycan gate", "#B64336", "X", 40, 0.90, 5),
        ("0–1 MILP diversity / quota", "#C57B2A", "o", 28, 0.88, 4),
        ("Selected (Top-20)", "#0F4D92", "D", 44, 0.96, 6),
    ]
    for cname, col, mk, sz, alp, zord in style_b:
        sub = hi[hi["cat"] == cname]
        if sub.empty:
            continue
        ax_b.scatter(sub["orth_min"], sub["chai"], s=sz, marker=mk, facecolor=col, edgecolor="white", lw=0.55, alpha=alp, zorder=zord)

    # Callout 4 iconic excluded high-scoring examples + Lead C1
    ann_specs = [
        ("boltz2_core_L96_b011_r0__mpnn_surf_6", "Lead C1 (0.898)", (-14, 18), "right", "#0F4D92"),
        ("boltz2_core_L96_b011_r0", "C1 parent (NG)", (-54, -26), "right", "#B64336"),
        ("boltz2_core_L96_b011_r0__ng_11", "C1 sibling (≥50% id)", (-34, 4), "right", "#92400E"),
        ("il7ra_wide_L80_rank_1__combo_3", "L80_combo_3 (0.892)", (-16, -24), "right", "#6E4C94"),
    ]
    for did, lbl, off, ha_v, col_t in ann_specs:
        hit = hi[hi["design_id"].astype(str) == did]
        if hit.empty:
            continue
        r0 = hit.iloc[0]
        t_an = ax_b.annotate(
            lbl, xy=(float(r0["orth_min"]), float(r0["chai"])),
            xytext=off, textcoords="offset points",
            fontsize=8.8, color=col_t, ha=ha_v, va="center",
            arrowprops={"arrowstyle": "-", "color": col_t, "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
            zorder=8,
        )
        t_an.set_path_effects(fx_w)

    handles_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#0F4D92", markeredgecolor="white", markersize=6.2, label="Selected (13)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#C57B2A", markeredgecolor="white", markersize=6.0, label="MILP diversity (42)"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#B64336", markeredgecolor="white", markersize=6.2, label="Liability/glycan (10)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7AA6D2", markeredgecolor="white", markersize=5.8, label="Orthogonal fail (206)"),
    ]
    ax_b.legend(handles=handles_b, loc="lower left", frameon=False, fontsize=8.8, handletextpad=0.25, labelspacing=0.28)
    ax_b.set_xlim(0.28, 0.89)
    ax_b.set_ylim(0.15, 0.86)
    ax_b.set_xlabel("min(Protenix, Boltz-2) ipSAE", fontsize=10.6)
    ax_b.set_ylabel("Chai-1 ipTM", fontsize=10.6)
    despine(ax_b, grid=False)
    panel_hdr(ax_b, "B", "Orthogonal failure vs. MILP exclusion", x_let=-0.16, x_tit=0.0, y=1.08)

    # ------------------------------------------------------------------
    # Panel C: 53-cluster deep validation pool (20 selected vs 33 excluded)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    f = funnel.copy()
    f["sel"] = f["decision"].astype(str).str.startswith("selected")
    f["af2_fail"] = f["pass_pxd_af2ig_5gates"].astype(str).str.lower() == "false"
    f["orth_3s_floor"] = np.minimum.reduce([
        f["ptx_min_med"].astype(float),
        f["btz_min_med"].astype(float),
        f["chai_med"].astype(float),
    ])

    ax_c.axhline(0.60, color="#52525B", lw=0.85, ls="--", zorder=2)
    # Plot groups
    m_sel = f["sel"]
    m_af2 = (~m_sel) & f["af2_fail"]
    m_orth = (~m_sel) & (~m_af2) & (f["b_eligible"] == 0)
    m_alt = (~m_sel) & (~m_af2) & (~m_orth) & (f["decision"] == "alternate")
    m_elig = (~m_sel) & (~m_af2) & (~m_orth) & (~m_alt)

    ax_c.scatter(f.loc[m_elig, "esm_mean"], f.loc[m_elig, "orth_3s_floor"], s=34, marker="o", facecolor="#94A3B8", edgecolor="white", lw=0.5, label=f"Eligible, quota-capped ({int(m_elig.sum())})", zorder=3)
    ax_c.scatter(f.loc[m_alt, "esm_mean"], f.loc[m_alt, "orth_3s_floor"], s=40, marker="s", facecolor="#C57B2A", edgecolor="white", lw=0.55, label=f"Backup alternates ({int(m_alt.sum())})", zorder=4)
    ax_c.scatter(f.loc[m_orth, "esm_mean"], f.loc[m_orth, "orth_3s_floor"], s=42, marker="v", facecolor="#6E4C94", edgecolor="white", lw=0.55, label=f"Multi-seed < 2/3 gate ({int(m_orth.sum())})", zorder=5)
    ax_c.scatter(f.loc[m_af2, "esm_mean"], f.loc[m_af2, "orth_3s_floor"], s=50, marker="X", facecolor="#B64336", edgecolor="white", lw=0.55, label=f"AF2-IG fail ({int(m_af2.sum())})", zorder=5)
    ax_c.scatter(f.loc[m_sel, "esm_mean"], f.loc[m_sel, "orth_3s_floor"], s=50, marker="D", facecolor="#0F4D92", edgecolor="white", lw=0.60, label=f"Selected Top-20 ({int(m_sel.sum())})", zorder=6)

    for cid_t, lbl_t, off_t, col_t in (
        (1,   "Lead C1", (-8, -18), "#0F4D92"),
        (36,  "C36 (Chai 0.28)", (-10, 14), "#6E4C94"),
        (178, "C178 (PXD cap)", (-32, -38), "#52525B"),
        (45,  "C45 (alt.)", (34, -28), "#92400E"),
    ):
        hit = f[f["cluster_raw"] == cid_t]
        if hit.empty:
            continue
        r0 = hit.iloc[0]
        tc = ax_c.annotate(
            lbl_t, xy=(float(r0["esm_mean"]), float(r0["orth_3s_floor"])),
            xytext=off_t, textcoords="offset points",
            fontsize=8.8, color=col_t, ha="center", va="center",
            arrowprops={"arrowstyle": "-", "color": col_t, "lw": 0.72, "shrinkA": 2, "shrinkB": 4},
            zorder=8,
        )
        tc.set_path_effects(fx_w)

    ax_c.set_xlim(0.70, 0.915)
    ax_c.set_ylim(0.24, 0.84)
    ax_c.set_xlabel("5-seed ESMFold2 ipSAE mean", fontsize=10.6)
    ax_c.set_ylabel("3-seed min(PTX, BTZ, Chai)", fontsize=10.6)
    ax_c.legend(loc="lower left", frameon=False, fontsize=8.6, handletextpad=0.25, labelspacing=0.25)
    despine(ax_c, grid=False)
    panel_hdr(ax_c, "C", "53-cluster deep validation pool", x_let=-0.18, x_tit=0.0, y=1.08)

    # ------------------------------------------------------------------
    # Panel D: Representative excluded high-scoring designs multi-gate scorecard
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_xlim(-0.5, 5.5)
    ax_d.set_ylim(-0.6, 7.6)
    ax_d.invert_yaxis()

    gates = ["ESM2\n≥0.80", "PTX/BTZ\n≥0.75", "Chai-1\n≥0.60", "Chem &\nglycan", "AF2-IG\n5 gates", "<50% &\nquota"]
    # Status: 1 = pass (navy), 0 = fail/excluded (crimson/amber), -1 = not advanced (light grey)
    cases = [
        ("Lead C1 (0.898)",       [1, 1, 1, 1, 1, 1], "Selected"),
        ("C1 parent (0.890)",     [1, 1, 1, 0, -1, -1], "NG liability"),
        ("C1 sibling (0.891)",    [1, 1, 1, 1, -1, 0], "≥50% id to C1"),
        ("L80_combo_3 (0.892)",   [1, 1, 0, 1, -1, -1], "Chai-1 = 0.52"),
        ("C88 R11 (0.856)",       [1, 0, 0, 1, -1, -1], "Overfit / 6.5 Å"),
        ("C36 (0.843)",           [1, 0, 0, 1, 1, -1], "3-seed Chai 0.28"),
        ("C178 (0.838)",          [1, 1, 1, 1, 1, 0], "20-seat PXD cap"),
        ("C45 (0.837)",           [1, 1, 1, 1, 1, 0], "Backup alternate"),
    ]
    col_map = {1: "#0F4D92", 0: "#B64336", -1: "#E4E4E7"}
    sym_map = {1: "✓", 0: "×", -1: "–"}
    for r_i, (name_r, vals_r, note_r) in enumerate(cases):
        if r_i == 0:
            ax_d.add_patch(Rectangle((-0.48, -0.44), 5.96, 0.88, facecolor="#EFF6FF", edgecolor="none", zorder=0))
        for c_i, st in enumerate(vals_r):
            fc = "#C57B2A" if (st == 0 and c_i == 5) else col_map[st]
            ax_d.add_patch(Rectangle((c_i - 0.36, r_i - 0.32), 0.72, 0.64, facecolor=fc, edgecolor="white", lw=0.8, alpha=0.92 if st != -1 else 0.75, zorder=2))
            if st == 1:
                ax_d.plot([c_i - 0.14, c_i - 0.03, c_i + 0.15], [r_i + 0.01, r_i + 0.12, r_i - 0.12], color="white", lw=1.65, solid_capstyle="round", solid_joinstyle="round", zorder=4)
            else:
                ax_d.text(c_i, r_i, sym_map[st], fontsize=10.2, color="white" if st == 0 else "#71717A", ha="center", va="center", zorder=4)
        ax_d.text(5.62, r_i, note_r, fontsize=8.8, color="#0F4D92" if r_i == 0 else "#52525B", ha="left", va="center", clip_on=False)

    ax_d.set_xticks(range(len(gates)))
    ax_d.set_xticklabels(gates, fontsize=8.8)
    ax_d.set_yticks(range(len(cases)))
    ax_d.set_yticklabels([c[0] for c in cases], fontsize=9.2)
    ax_d.get_yticklabels()[0].set_color("#0F4D92")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.spines["left"].set_visible(False)
    ax_d.spines["bottom"].set_visible(False)
    ax_d.tick_params(length=0)
    panel_hdr(ax_d, "D", "Representative excluded leads", x_let=-0.34, x_tit=0.0, y=1.08)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_PDF, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"WROTE {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
