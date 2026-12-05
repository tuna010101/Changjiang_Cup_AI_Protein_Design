#!/usr/bin/env python3
"""Figure 1 for Track 5 (TL1A): Trimer architecture, multi-engine funnel, and C3-clean geometry.

Follows the shared F4P / Nature house style (f4p_style.py) matching the main IL-7Ra figures:
- Compact 11.8 x 8.0 in canvas for crisp legibility at 880 px GitHub README width
- Unified Lato typography, inline bold panel letters + titles, despined axes
- Coherent navy/emerald/amber/plum palette, pure English copy, zero footer.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
STYLE_DIR = ROOT / "runs" / "portfolio_nov30" / "scripts"
sys.path.insert(0, str(STYLE_DIR))
import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

TRIMER_PDB = TRACK / "data" / "pdbs" / "tl1a_2re9_trimer_clean.pdb"
MASTER_CSV = TRACK / "runs" / "02_esmfold2_official" / "master_trimer_ranked.csv"
CONS_CSV = TRACK / "runs" / "03_orthogonal_validation" / "orthogonal_consensus.csv"
FIG_DIR = TRACK / "figures"
RENDER_DIR = FIG_DIR / "_renders"

CMAP_IPSAE = LinearSegmentedColormap.from_list("f4p_tl1a_ipsae", ["#7FB3D5", "#1D69A6", "#0B2545"])
CMAP_BTZ = LinearSegmentedColormap.from_list("f4p_tl1a_btz", ["#CBD5E1", "#3775BA", "#0F4D92", "#009E73"])


def hex_rgb(hx: str) -> list[float]:
    hx = hx.lstrip("#")
    return [int(hx[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def despine(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"], labelsize=9.5)
    ax.set_axisbelow(True)
    ax.grid(grid, color="#E2E8F0", alpha=0.65, linewidth=0.65, zorder=0)


def panel_head(ax, letter: str, title: str, x_let: float = -0.10, x_tit: float = -0.02, y: float = 1.065) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.2, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=12.2, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )


def render_trimer_overview(out_png: Path) -> None:
    if os.environ.get("TL1A_SKIP_RAY", "0") == "1" and out_png.exists() and out_png.stat().st_size > 10_000:
        return
    try:
        import pymol
        pymol.finish_launching(["pymol", "-cq"])
        from pymol import cmd
    except ImportError:
        if out_png.exists() and out_png.stat().st_size > 10_000:
            return
        raise

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("fog", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("ambient_occlusion_mode", 0)
    cmd.set("light_count", 2)
    cmd.set("ambient", 0.42)
    cmd.set("direct", 0.60)
    cmd.set("specular", 0.15)
    cmd.set("spec_reflect", 0.22)
    cmd.set("shininess", 28)
    cmd.set("reflect", 0.10)
    cmd.set("antialias", 2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_sampling", 10)
    cmd.set("surface_quality", 1)
    cmd.set("transparency_mode", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("ray_transparency_shadows", 0)

    cmd.load(str(TRIMER_PDB), "trimer")
    cmd.hide("everything", "all")
    cmd.show("cartoon", "trimer")
    cmd.show("surface", "trimer")

    cmd.set_color("c_A_surf", hex_rgb("#CFE2F3"))
    cmd.set_color("c_A_cart", hex_rgb("#0F4D92"))
    cmd.set_color("c_B_surf", hex_rgb("#DDF3DE"))
    cmd.set_color("c_B_cart", hex_rgb("#2E8B57"))
    cmd.set_color("c_C_surf", hex_rgb("#E2E8F0"))
    cmd.set_color("c_C_cart", hex_rgb("#64748B"))
    cmd.set_color("c_hot_a", hex_rgb("#E69F00"))
    cmd.set_color("c_hot_b", hex_rgb("#D63E2F"))
    cmd.set_color("c_gly", hex_rgb("#882255"))

    for ch, s_col, c_col, tr in (
        ("A", "c_A_surf", "c_A_cart", 0.62),
        ("B", "c_B_surf", "c_B_cart", 0.62),
        ("C", "c_C_surf", "c_C_cart", 0.72),
    ):
        sel = f"trimer and chain {ch}"
        cmd.set("surface_color", s_col, sel)
        cmd.set("cartoon_color", c_col, sel)
        cmd.set("transparency", tr, sel)

    cmd.select("hotA", "trimer and chain A and resi 103+156+158+207+208+209+239+241")
    cmd.select("hotB", "trimer and chain B and resi 175+176+187+188+190+192")
    cmd.set("surface_color", "c_hot_a", "hotA")
    cmd.set("cartoon_color", "c_hot_a", "hotA")
    cmd.set("transparency", 0.15, "hotA")
    cmd.set("surface_color", "c_hot_b", "hotB")
    cmd.set("cartoon_color", "c_hot_b", "hotB")
    cmd.set("transparency", 0.15, "hotB")
    cmd.show("spheres", "trimer and resi 133+229 and name ND2")
    cmd.color("c_gly", "trimer and resi 133+229 and name ND2")
    cmd.set("sphere_scale", 1.15, "trimer and resi 133+229 and name ND2")

    cmd.orient("trimer")
    cmd.turn("x", -55)
    cmd.turn("y", 18)
    cmd.zoom("trimer", 4.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd.png(str(out_png), 1400, 1250, dpi=300, ray=1)

    img = Image.open(out_png).convert("RGB")
    arr = np.asarray(img)
    mask = np.any(arr < 248, axis=2)
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad = 16
    img.crop(
        (max(0, xs[0] - pad), max(0, ys[0] - pad), min(arr.shape[1], xs[-1] + pad), min(arr.shape[0], ys[-1] + pad))
    ).save(out_png, dpi=(300, 300))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trimer_png = RENDER_DIR / "tl1a_2re9_overview.png"
    render_trimer_overview(trimer_png)

    master = [r for r in csv.DictReader(MASTER_CSV.open()) if r["status"] == "ok"]
    cons = list(csv.DictReader(CONS_CSV.open()))

    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(11.8, 8.0), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.04, 1.12], height_ratios=[1.0, 1.02],
        left=0.070, right=0.968, top=0.915, bottom=0.085,
        wspace=0.33, hspace=0.42,
    )

    # Panel A: 2RE9 Trimer architecture (frameless Studio render + clean swatch legend)
    ax_a = fig.add_subplot(gs[0, 0])
    im_arr = np.asarray(Image.open(trimer_png).convert("RGB"))
    ih, iw = im_arr.shape[:2]
    ax_a.imshow(im_arr, interpolation="lanczos")
    ax_a.set_xlim(-iw * 0.04, iw * 1.04)
    ax_a.set_ylim(ih * 1.16, -ih * 0.16)
    ax_a.axis("off")
    panel_head(ax_a, "A", "TL1A homotrimer & target cleft (PDB 2RE9)", x_let=-0.06, x_tit=0.02, y=1.065)

    handles_a = [
        Patch(facecolor="#0F4D92", edgecolor="none", label="Chain A (cleft)"),
        Patch(facecolor="#2E8B57", edgecolor="none", label="Chain B (cleft)"),
        Patch(facecolor="#64748B", edgecolor="none", label="Chain C (≥ 2.5 Å)"),
        Patch(facecolor="#E69F00", edgecolor="none", label="14 cleft hotspots"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#882255", markersize=6.8, label="6× N133/N229"),
    ]
    ax_a.legend(
        handles=handles_a, loc="upper center", bbox_to_anchor=(0.50, 1.02),
        ncol=3, frameon=False, fontsize=8.6, handlelength=1.1,
        columnspacing=0.80, handletextpad=0.35, labelspacing=0.26, borderaxespad=0.0,
    )
    ax_a.text(
        0.50, 0.01, "Inter-protomer A/B groove · symmetric C3 steric & glycan screen",
        transform=ax_a.transAxes, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#475569",
    )

    # Panel B: Official Full-Trimer ESMFold2 ipSAE by generator family
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, grid=True)
    ax_b.xaxis.grid(False)
    fam_order = [
        ("pxdesign", "PXDesign", "#0F4D92"),
        ("mosaic", "Mosaic-Boltz2", "#009E73"),
        ("rfd3", "RFdiffusion3", "#D97706"),
        ("bindcraft", "BindCraft", "#7E579A"),
    ]
    rng = np.random.default_rng(42)
    for idx, (fkey, _flab, col) in enumerate(fam_order):
        vals = np.array([float(r["trimer_ipsae_max"]) for r in master if r["family"] == fkey])
        if len(vals) == 0:
            continue
        if len(vals) >= 10:
            vp = ax_b.violinplot([vals], positions=[idx], widths=0.58, showextrema=False, bw_method=0.35)
            for b in vp["bodies"]:
                b.set_facecolor(col)
                b.set_edgecolor(col)
                b.set_alpha(0.20)
                b.set_linewidth(0.8)
        x_jit = idx + rng.uniform(-0.17, 0.17, size=len(vals))
        ax_b.scatter(x_jit, vals, s=24, color=col, alpha=0.78, edgecolors="white", linewidths=0.4, zorder=3)
        med = float(np.median(vals))
        mx = float(np.max(vals))
        n50 = int((vals >= 0.50).sum())
        ax_b.plot([idx - 0.24, idx + 0.24], [med, med], color=F4P["ink"], lw=2.0, solid_capstyle="round", zorder=4)
        y_txt = max(mx + 0.035, 0.54) if mx < 0.50 else mx + 0.035
        ax_b.text(
            idx, y_txt, f"n = {len(vals)}\nmax {mx:.2f} (≥0.5: {n50})",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#334155", linespacing=1.10,
        )
    ax_b.axhline(0.50, ls=(0, (3.2, 1.8)), color="#64748B", lw=1.0, label="0.50 gate")
    ax_b.axhline(0.70, ls=(0, (1.4, 1.4)), color="#B64342", lw=1.1, label="0.70 tier")
    ax_b.set_xticks(range(len(fam_order)))
    ax_b.set_xticklabels([x[1] for x in fam_order], fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("Full-trimer ESMFold2 ipSAE", fontsize=10.8)
    ax_b.set_ylim(-0.04, 1.05)
    ax_b.set_xlim(-0.52, len(fam_order) - 0.48)
    ax_b.legend(frameon=False, loc="upper right", fontsize=8.8)
    panel_head(ax_b, "B", "Trimer scoring funnel (n = 291 Cys-free)", x_let=-0.12, x_tit=-0.03, y=1.065)

    # Panel C: C3-invariant Chain C clearance vs 6-site Glycan distance
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 0.042], wspace=0.05)
    ax_c = fig.add_subplot(gs_c[0, 0])
    cax_c = fig.add_subplot(gs_c[0, 1])
    despine(ax_c, grid=True)
    cc = np.array([float(r["c3_xtal_chainC_min_A"]) for r in master if r["c3_xtal_chainC_min_A"]])
    gly = np.array([float(r["c3_glycan_min_A"]) for r in master if r["c3_glycan_min_A"]])
    ips = np.array([float(r["trimer_ipsae_max"]) for r in master if r["c3_xtal_chainC_min_A"]])
    clean = (cc >= 2.5) & (gly >= 3.0)
    ax_c.axvspan(0, 2.5, color="#F6CFCB", alpha=0.28, zorder=0)
    ax_c.axhspan(0, 3.0, color="#F6CFCB", alpha=0.28, zorder=0)
    ax_c.axvline(2.5, ls=(0, (3.2, 1.8)), color="#B64342", lw=1.05)
    ax_c.axhline(3.0, ls=(0, (3.2, 1.8)), color="#B64342", lw=1.05)
    ax_c.scatter(cc[~clean], gly[~clean], s=26, color="#94A3B8", marker="x", linewidths=1.0, label=f"Steric/glycan clash ({(~clean).sum()})")
    ax_c.scatter(
        cc[clean & (ips < 0.5)], gly[clean & (ips < 0.5)],
        s=26, color="#CBD5E1", alpha=0.82, edgecolors="white", linewidths=0.35,
        label=f"Clean, ipSAE < 0.50 ({(clean & (ips < 0.5)).sum()})",
    )
    hi = clean & (ips >= 0.5)
    norm_c = Normalize(vmin=0.50, vmax=0.82)
    ax_c.scatter(
        cc[hi], gly[hi], s=56, c=ips[hi], cmap=CMAP_IPSAE, norm=norm_c,
        edgecolors=F4P["ink"], linewidths=0.65, zorder=4,
        label=f"Clean, ipSAE ≥ 0.50 ({hi.sum()})",
    )
    ax_c.set_xlabel("Min distance to crystal Chain C (Å)", fontsize=10.8)
    ax_c.set_ylabel("Min distance to 6× N133/N229 (Å)", fontsize=10.8)
    ax_c.set_xlim(0, max(cc) + 1.5)
    ax_c.set_ylim(0, max(gly) + 2.8)
    ax_c.legend(frameon=False, loc="upper right", fontsize=8.5, handletextpad=0.35, labelspacing=0.26)
    panel_head(ax_c, "C", "C3 steric & 6-site N-glycan gate", x_let=-0.13, x_tit=-0.03, y=1.065)

    cb_c = fig.colorbar(plt.cm.ScalarMappable(norm=norm_c, cmap=CMAP_IPSAE), cax=cax_c)
    cax_c.grid(False)
    cb_c.outline.set_linewidth(0.8)
    cb_c.outline.set_edgecolor("#94A3B8")
    cb_c.ax.tick_params(labelsize=8.6, length=2.8, width=0.9, colors=F4P["ink"])
    cb_c.set_label("Trimer ipSAE", fontsize=9.8)

    # Panel D: Multi-Oracle Orthogonal Scatter
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 0.042], wspace=0.05)
    ax_d = fig.add_subplot(gs_d[0, 0])
    cax_d = fig.add_subplot(gs_d[0, 1])
    despine(ax_d, grid=True)
    pts = [r for r in cons if r.get("esm_ipsae") and r.get("chai_ipsae") and r.get("btz_ipsae")]
    x_e = np.array([float(r["esm_ipsae"]) for r in pts])
    y_c = np.array([float(r["chai_ipsae"]) for r in pts])
    z_b = np.array([float(r["btz_ipsae"]) for r in pts])
    norm_d = Normalize(vmin=0.0, vmax=0.92)
    ax_d.add_patch(plt.Rectangle((0.45, 0.45), 0.45, 0.49, facecolor="#F0F9FF", edgecolor="none", zorder=0))
    ax_d.scatter(
        x_e, y_c, c=z_b, s=58, cmap=CMAP_BTZ, norm=norm_d,
        edgecolors=F4P["ink"], linewidths=0.6, zorder=3,
    )
    ax_d.axvline(0.45, ls=(0, (3.2, 1.8)), color="#64748B", lw=0.95)
    ax_d.axhline(0.45, ls=(0, (3.2, 1.8)), color="#64748B", lw=0.95)
    ann_ids = {
        "tl1a_tri_px2_dr3de_L76_rank10": ("T02 (dr3de_L76)", (-26, -34), "center"),
        "tl1a_tri_px1_floor_L80_rank5": ("floor_L80_r5", (-12, 8), "right"),
        "tl1a_px_acc2_floor_L_rank4": ("T05 parent", (10, 8), "left"),
        "tl1a_tri_px1_floor_L80_rank4": ("T06 parent", (-6, 14), "center"),
    }
    for r in pts:
        did = r["design_id"]
        if did in ann_ids:
            lab, off, ha = ann_ids[did]
            ax_d.annotate(
                lab,
                (float(r["esm_ipsae"]), float(r["chai_ipsae"])),
                xytext=off, textcoords="offset points",
                fontsize=8.7, fontweight="bold", ha=ha, va="center", color=F4P["ink"],
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8, shrinkA=1, shrinkB=3),
                zorder=5,
            )
    ax_d.set_xlabel("ESMFold2 full-trimer ipSAE", fontsize=10.8)
    ax_d.set_ylabel("Chai-1 MSA full-trimer ipSAE", fontsize=10.8)
    ax_d.set_xlim(-0.04, 0.90)
    ax_d.set_ylim(-0.04, 0.94)
    panel_head(ax_d, "D", "Three-predictor trimer consensus", x_let=-0.13, x_tit=-0.03, y=1.065)

    cb_d = fig.colorbar(plt.cm.ScalarMappable(norm=norm_d, cmap=CMAP_BTZ), cax=cax_d)
    cax_d.grid(False)
    cb_d.outline.set_linewidth(0.8)
    cb_d.outline.set_edgecolor("#94A3B8")
    cb_d.ax.tick_params(labelsize=8.6, length=2.8, width=0.9, colors=F4P["ink"])
    cb_d.set_label("Boltz-2 trimer ipSAE", fontsize=9.8)

    out_png = FIG_DIR / "fig1_tl1a_trimer_strategy.png"
    out_pdf = FIG_DIR / "fig1_tl1a_trimer_strategy.pdf"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[fig1] wrote {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
