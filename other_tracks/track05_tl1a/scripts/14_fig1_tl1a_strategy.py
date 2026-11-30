#!/root/miniconda3/bin/python
"""Figure 1 for Track 5 (TL1A): Trimer architecture, multi-engine funnel, and C3-clean geometry.

Pure English labels, zero footer, 300 dpi PNG + PDF under track05_tl1a/figures/.
Uses PyMOL gallery_glass render of 2RE9 homotrimer for Panel A, composited with
real metrics from master_trimer_ranked.csv and orthogonal_consensus.csv.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

import pymol
pymol.finish_launching(["pymol", "-cq"])
from pymol import cmd

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
STYLE_DIR = ROOT / "runs" / "portfolio_nov30" / "scripts"
sys.path.insert(0, str(STYLE_DIR))
import f4p_style  # noqa: E402

TRIMER_PDB = TRACK / "data" / "pdbs" / "tl1a_2re9_trimer_clean.pdb"
MASTER_CSV = TRACK / "runs" / "02_esmfold2_official" / "master_trimer_ranked.csv"
CONS_CSV = TRACK / "runs" / "03_orthogonal_validation" / "orthogonal_consensus.csv"
FIG_DIR = TRACK / "figures"
RENDER_DIR = FIG_DIR / "_renders"


def hex_rgb(hx: str) -> list[float]:
    hx = hx.lstrip("#")
    return [int(hx[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


def render_trimer_overview(out_png: Path) -> None:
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

    for ch, s_col, c_col, tr in (("A", "c_A_surf", "c_A_cart", 0.62), ("B", "c_B_surf", "c_B_cart", 0.62), ("C", "c_C_surf", "c_C_cart", 0.72)):
        sel = f"trimer and chain {ch}"
        cmd.set("surface_color", s_col, sel)
        cmd.set("cartoon_color", c_col, sel)
        cmd.set("transparency", tr, sel)

    # Highlight A/B inter-protomer hotspots and N133/N229 glycans
    cmd.select("hotA", "trimer and chain A and resi 103+156+158+207+208+209+239+241")
    cmd.select("hotB", "trimer and chain B and resi 175+176+187+188+190+192")
    cmd.select("glys", "trimer and resi 133+229 and name CA+CB+CG+ND2")
    cmd.set("surface_color", "c_hot_a", "hotA")
    cmd.set("cartoon_color", "c_hot_a", "hotA")
    cmd.set("transparency", 0.15, "hotA")
    cmd.set("surface_color", "c_hot_b", "hotB")
    cmd.set("cartoon_color", "c_hot_b", "hotB")
    cmd.set("transparency", 0.15, "hotB")
    cmd.show("spheres", "trimer and resi 133+229 and name ND2")
    cmd.color("c_gly", "trimer and resi 133+229 and name ND2")
    cmd.set("sphere_scale", 1.15, "trimer and resi 133+229 and name ND2")

    # Orient looking into the A/B cleft slightly tilted down the C3 axis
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
    img.crop((max(0, xs[0]-pad), max(0, ys[0]-pad), min(arr.shape[1], xs[-1]+pad), min(arr.shape[0], ys[-1]+pad))).save(out_png, dpi=(300, 300))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trimer_png = RENDER_DIR / "tl1a_2re9_overview.png"
    render_trimer_overview(trimer_png)

    master = [r for r in csv.DictReader(MASTER_CSV.open()) if r["status"] == "ok"]
    cons = list(csv.DictReader(CONS_CSV.open()))

    f4p_style.apply_f4p_style()
    fig = plt.figure(figsize=(16.0, 10.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.35)

    # Panel A: 2RE9 Trimer architecture
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(Image.open(trimer_png))
    ax_a.set_ylim(ax_a.get_ylim()[0] * 1.18, -20)
    ax_a.axis("off")
    ax_a.set_title("A   TL1A Homotrimer (PDB 2RE9)", loc="left", fontsize=13.5, fontweight="bold", pad=8)
    ax_a.text(0.02, 0.01, "Chain A (blue) + Chain B (green): target cleft\nAmber/Red: 14 hotspots (DR3 DE-loop, Floor, C03V)\nChain C (slate): >=2.5 \u00c5 steric exclusion | Spheres: 6x N133/N229",
              transform=ax_a.transAxes, fontsize=8.8, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1", alpha=0.95))

    # Panel B: Official Full-Trimer ESMFold2 ipSAE by generator family
    ax_b = fig.add_subplot(gs[0, 1])
    fam_order = [("pxdesign", "PXDesign", "#0F4D92"), ("mosaic", "Mosaic-Boltz2", "#2E8B57"),
                 ("rfd3", "RFdiffusion3", "#E69F00"), ("bindcraft", "BindCraft", "#882255")]
    rng = np.random.default_rng(42)
    for idx, (fkey, flab, col) in enumerate(fam_order):
        vals = np.array([float(r["trimer_ipsae_max"]) for r in master if r["family"] == fkey])
        if len(vals) == 0:
            continue
        x_jit = idx + rng.uniform(-0.22, 0.22, size=len(vals))
        ax_b.scatter(x_jit, vals, s=26, color=col, alpha=0.72, edgecolors="white", linewidths=0.4, zorder=3)
        med = float(np.median(vals))
        mx = float(np.max(vals))
        n50 = int((vals >= 0.50).sum())
        ax_b.plot([idx - 0.28, idx + 0.28], [med, med], color="#1C1C1C", lw=2.0, zorder=4)
        y_txt = max(mx + 0.03, 0.53) if mx < 0.50 else mx + 0.03
        ax_b.text(idx, y_txt, f"n={len(vals)}\nmax {mx:.2f}\n(>=0.5: {n50})", ha="center", va="bottom", fontsize=8.8, color="#334155")
    ax_b.axhline(0.50, ls="--", color="#64748B", lw=1.1, label="Threshold 0.50")
    ax_b.axhline(0.70, ls=":", color="#B64342", lw=1.2, label="Elite 0.70")
    ax_b.set_xticks(range(len(fam_order)))
    ax_b.set_xticklabels([x[1] for x in fam_order], fontsize=10.5)
    ax_b.set_ylabel("Official Full-Trimer ESMFold2 ipSAE")
    ax_b.set_ylim(-0.04, 1.00)
    ax_b.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax_b.set_title("B   Trimer Scoring Funnel (n = 291 Unique 0-Cys)", loc="left", fontsize=13.5, fontweight="bold", pad=8)

    # Panel C: C3-invariant Chain C clearance vs 6-site Glycan distance
    ax_c = fig.add_subplot(gs[1, 0])
    cc = np.array([float(r["c3_xtal_chainC_min_A"]) for r in master if r["c3_xtal_chainC_min_A"]])
    gly = np.array([float(r["c3_glycan_min_A"]) for r in master if r["c3_glycan_min_A"]])
    ips = np.array([float(r["trimer_ipsae_max"]) for r in master if r["c3_xtal_chainC_min_A"]])
    clean = (cc >= 2.5) & (gly >= 3.0)
    ax_c.axvspan(0, 2.5, color="#F6CFCB", alpha=0.35, zorder=0)
    ax_c.axhspan(0, 3.0, color="#F6CFCB", alpha=0.35, zorder=0)
    ax_c.axvline(2.5, ls="--", color="#B64342", lw=1.2)
    ax_c.axhline(3.0, ls="--", color="#B64342", lw=1.2)
    ax_c.scatter(cc[~clean], gly[~clean], s=28, color="#94A3B8", marker="x", label=f"Rejected ({(~clean).sum()})")
    sc = ax_c.scatter(cc[clean & (ips < 0.5)], gly[clean & (ips < 0.5)], s=26, color="#93C5FD", alpha=0.75, label=f"C3-clean <0.50 ({(clean & (ips < 0.5)).sum()})")
    hi = clean & (ips >= 0.5)
    ax_c.scatter(cc[hi], gly[hi], s=58, c=ips[hi], cmap="viridis", vmin=0.50, vmax=0.82, edgecolors="#1C1C1C", linewidths=0.7, zorder=4, label=f"C3-clean >=0.50 ({hi.sum()}/32)")
    ax_c.set_xlabel("Min Distance to Crystal Chain C (\u00c5)")
    ax_c.set_ylabel("Min Distance to 6x Asn133/Asn229 Sites (\u00c5)")
    ax_c.set_xlim(0, max(cc) + 1.5)
    ax_c.set_ylim(0, max(gly) + 2.5)
    ax_c.legend(frameon=False, loc="upper right", fontsize=9.0)
    ax_c.set_title("C   C3-Invariant Steric & N-Glycan Clearance Gate", loc="left", fontsize=13.5, fontweight="bold", pad=8)

    # Panel D: Multi-Oracle Orthogonal Scatter (ESMFold2 vs Chai-1 MSA, colored by Boltz-2)
    ax_d = fig.add_subplot(gs[1, 1])
    pts = [r for r in cons if r.get("esm_ipsae") and r.get("chai_ipsae") and r.get("btz_ipsae")]
    x_e = np.array([float(r["esm_ipsae"]) for r in pts])
    y_c = np.array([float(r["chai_ipsae"]) for r in pts])
    z_b = np.array([float(r["btz_ipsae"]) for r in pts])
    sc_d = ax_d.scatter(x_e, y_c, c=z_b, s=62, cmap="plasma", vmin=0.0, vmax=0.93, edgecolors="#1C1C1C", linewidths=0.6, zorder=3)
    cb = fig.colorbar(sc_d, ax=ax_d, pad=0.02, shrink=0.88)
    cb.set_label("Boltz-2 Trimer ipSAE", fontsize=10)
    ax_d.axvline(0.45, ls="--", color="#94A3B8", lw=1.0)
    ax_d.axhline(0.45, ls="--", color="#94A3B8", lw=1.0)
    # Annotate top 4 triple-oracle stars cleanly
    ann_ids = {
        "tl1a_tri_px2_dr3de_L76_rank10": ("dr3de_L76_r10", (-95, -34)),
        "tl1a_tri_px1_floor_L80_rank5": ("floor_L80_r5", (-90, 6)),
        "tl1a_px_acc2_floor_L_rank4": ("acc2_floor_r4", (12, 8)),
        "tl1a_tri_px1_floor_L80_rank4": ("floor_L80_r4", (-10, 14)),
    }
    for r in pts:
        did = r["design_id"]
        if did in ann_ids:
            lab, off = ann_ids[did]
            ax_d.annotate(lab, (float(r["esm_ipsae"]), float(r["chai_ipsae"])),
                          xytext=off, textcoords="offset points", fontsize=8.8, fontweight="bold",
                          arrowprops=dict(arrowstyle="-", color="#475569", lw=0.7))
    ax_d.set_xlabel("ESMFold2 Full-Trimer ipSAE")
    ax_d.set_ylabel("Chai-1 MSA Full-Trimer ipSAE")
    ax_d.set_xlim(-0.04, 0.90)
    ax_d.set_ylim(-0.04, 0.94)
    ax_d.set_title("D   3-Oracle Consensus (ESMFold2 / Chai-1 MSA / Boltz-2)", loc="left", fontsize=13.5, fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.94, bottom=0.07)
    out_png = FIG_DIR / "fig1_tl1a_trimer_strategy.png"
    out_pdf = FIG_DIR / "fig1_tl1a_trimer_strategy.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig1] wrote {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
