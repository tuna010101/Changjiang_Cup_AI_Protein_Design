#!/usr/bin/env python3
"""Figure 2 for Track 5 (TL1A): Atomic binding & trimer cleft engagement of TL1A Heroes.

Follows the shared F4P / Nature house style (f4p_style.py):
- Compact 12.2 x 5.5 in canvas for crisp legibility at 880 px GitHub README width
- 3-row x 3-col GridSpec locking Panel A/B/C headers on a shared horizontal baseline
- Clean frameless Studio-PyMOL renders with aligned architectural H-bond & metric tables below
- Unified Lato typography, pure English copy, zero footer.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
STYLE_DIR = ROOT / "runs" / "portfolio_nov30" / "scripts"
sys.path.insert(0, str(STYLE_DIR))
import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

MASTER_CSV = TRACK / "runs" / "02_esmfold2_official" / "master_trimer_ranked.csv"
FIG_DIR = TRACK / "figures"
RENDER_DIR = FIG_DIR / "_renders"

cmd = None


def _ensure_pymol() -> None:
    global cmd
    if cmd is None:
        import pymol
        pymol.finish_launching(["pymol", "-cq"])
        from pymol import cmd as _cmd
        cmd = _cmd


def hex_rgb(hx: str) -> list[float]:
    hx = hx.lstrip("#")
    return [int(hx[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def setup_glass_studio() -> None:
    _ensure_pymol()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("opaque_background", 1)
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
    cmd.set("ray_trace_mode", 0)
    cmd.set("antialias", 2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_sampling", 10)
    cmd.set("surface_quality", 1)
    cmd.set("transparency_mode", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("ray_transparency_shadows", 0)
    cmd.set("stick_radius", 0.18)
    cmd.set("stick_quality", 12)
    cmd.set("sphere_scale", 0.28)
    cmd.set("dash_radius", 0.065)
    cmd.set("dash_gap", 0.12)
    cmd.set("dash_length", 0.16)

    cmd.set_color("cA_surf", hex_rgb("#CFE2F3"))
    cmd.set_color("cA_cart", hex_rgb("#0F4D92"))
    cmd.set_color("cB_surf", hex_rgb("#DDF3DE"))
    cmd.set_color("cB_cart", hex_rgb("#2E8B57"))
    cmd.set_color("cC_surf", hex_rgb("#E2E8F0"))
    cmd.set_color("cC_cart", hex_rgb("#64748B"))
    cmd.set_color("b_surf", hex_rgb("#FFD580"))
    cmd.set_color("b_cart", hex_rgb("#D97706"))
    cmd.set_color("s_gold", hex_rgb("#7A4E00"))
    cmd.set_color("s_red", hex_rgb("#B64342"))
    cmd.set_color("dash_ink", hex_rgb("#3C3489"))
    cmd.set_color("gly_c", hex_rgb("#882255"))


def crop_png(path: Path, pad: int = 14) -> None:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    mask = np.any(arr < 248, axis=2)
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(ys) and len(xs):
        img.crop(
            (max(0, xs[0] - pad), max(0, ys[0] - pad), min(arr.shape[1], xs[-1] + pad), min(arr.shape[0], ys[-1] + pad))
        ).save(path, dpi=(300, 300))


def load_hero_trimer(cif_path: Path, perm: str) -> None:
    _ensure_pymol()
    cmd.reinitialize()
    setup_glass_studio()
    cmd.load(str(cif_path), "mol")
    cmd.alter(f"mol and chain {perm[0]}", "chain='XA'")
    cmd.alter(f"mol and chain {perm[1]}", "chain='XB'")
    cmd.alter(f"mol and chain {perm[2]}", "chain='XC'")
    cmd.alter("mol and chain XA", "chain='A'")
    cmd.alter("mol and chain XB", "chain='B'")
    cmd.alter("mol and chain XC", "chain='C'")
    cmd.sort("mol")
    cmd.hide("everything", "all")
    cmd.show("cartoon", "mol")
    cmd.show("surface", "mol")
    for ch, sc, cc, tr in (
        ("A", "cA_surf", "cA_cart", 0.68),
        ("B", "cB_surf", "cB_cart", 0.68),
        ("C", "cC_surf", "cC_cart", 0.78),
        ("D", "b_surf", "b_cart", 0.56),
    ):
        sel = f"mol and chain {ch}"
        cmd.set("surface_color", sc, sel)
        cmd.set("cartoon_color", cc, sel)
        cmd.set("transparency", tr, sel)


def render_overview(cif_path: Path, perm: str, out_png: Path) -> None:
    if os.environ.get("TL1A_SKIP_RAY", "0") == "1" and out_png.exists() and out_png.stat().st_size > 10_000:
        return
    try:
        _ensure_pymol()
    except ImportError:
        if out_png.exists() and out_png.stat().st_size > 10_000:
            return
        raise
    load_hero_trimer(cif_path, perm)
    gly_sel = "mol and chain A+B+C and resi 62+158 and name CA+ND2"
    cmd.show("spheres", gly_sel)
    cmd.color("gly_c", gly_sel)
    cmd.set("sphere_scale", 0.95, gly_sel)
    cmd.orient("mol and chain A+B+D")
    cmd.turn("x", -42)
    cmd.turn("y", 22)
    cmd.zoom("mol", 3.5)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd.png(str(out_png), 1350, 1250, dpi=300, ray=1)
    crop_png(out_png)


def render_pocket(cif_path: Path, perm: str, bonds: list[tuple], out_png: Path) -> None:
    if os.environ.get("TL1A_SKIP_RAY", "0") == "1" and out_png.exists() and out_png.stat().st_size > 10_000:
        return
    try:
        _ensure_pymol()
    except ImportError:
        if out_png.exists() and out_png.stat().st_size > 10_000:
            return
        raise
    load_hero_trimer(cif_path, perm)
    cmd.set("transparency", 0.78, "mol and chain A+B+D")
    cmd.set("transparency", 0.88, "mol and chain C")

    t_sels, b_sels = [], []
    for idx, ((tc, uresi, ta), (bresi, ba), _) in enumerate(bonds):
        c_resi = int(uresi) - 71
        sa = f"mol and chain {tc} and resi {c_resi} and name {ta}"
        sb = f"mol and chain D and resi {bresi} and name {ba}"
        cmd.show("sticks", f"mol and chain {tc} and resi {c_resi} and not name N+C+O+H")
        cmd.show("sticks", f"mol and chain D and resi {bresi} and not name N+C+O+H")
        t_sels.append(f"(mol and chain {tc} and resi {c_resi})")
        b_sels.append(f"(mol and chain D and resi {bresi})")
        cmd.show("spheres", f"{sa} or {sb}")
        cmd.distance(f"hb_{idx}", sa, sb, mode=0)
        cmd.hide("labels", f"hb_{idx}")
        cmd.set("dash_color", "dash_ink", f"hb_{idx}")

    if t_sels:
        tsel = " or ".join(t_sels)
        cmd.util.cnc(tsel)
        cmd.color("s_gold", f"({tsel}) and elem C")
        cmd.hide("surface", tsel)
    if b_sels:
        bsel = " or ".join(b_sels)
        cmd.util.cnc(bsel)
        cmd.color("s_red", f"({bsel}) and elem C")
        cmd.hide("surface", bsel)

    focus_sel = " or ".join(t_sels + b_sels)
    cmd.orient(focus_sel)
    cmd.turn("y", 18)
    cmd.turn("x", -15)
    cmd.zoom(focus_sel, 7.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd.png(str(out_png), 1350, 1250, dpi=300, ray=1)
    crop_png(out_png)


def _norm_square_image(path: Path, target: int = 1120) -> np.ndarray:
    """Pad cropped PyMOL render onto a pure-white uniform canvas so A/B/C share identical visual framing."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    scale = min((target - 48) / max(w, 1), (target - 48) / max(h, 1))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target, target), (255, 255, 255))
    canvas.paste(resized, ((target - nw) // 2, (target - nh) // 2))
    return np.asarray(canvas)


def main() -> None:
    master = {r["design_id"]: r for r in csv.DictReader(MASTER_CSV.open())}
    h1 = master["tl1a_tri_px2_dr3de_L76_rank10"]
    h2 = master["tl1a_px_acc1_floor_S_rank6"]

    ov_png = RENDER_DIR / "hero1_overview.png"
    p1_png = RENDER_DIR / "hero1_pocket.png"
    p2_png = RENDER_DIR / "hero2_pocket.png"

    h1_bonds = [
        (("A", 103, "NH1"), (20, "OD1"), ("A:Arg103 – Asp20", "2.0 Å", "salt bridge")),
        (("A", 232, "OD2"), (8, "NH1"), ("A:Asp232 – Arg8", "2.1 Å", "salt bridge")),
        (("A", 159, "OG1"), (72, "NH2"), ("A:Thr159 – Arg72", "2.4 Å", "H-bond")),
        (("A", 241, "OE2"), (50, "NH2"), ("A:Glu241 – Arg50", "2.5 Å", "salt bridge")),
    ]
    h2_bonds = [
        (("A", 207, "OD1"), (14, "OE1"), ("A:Asn207 – Glu14", "2.1 Å", "cleft floor")),
        (("B", 170, "NH2"), (13, "OE1"), ("B:Arg170 – Glu13", "2.1 Å", "B-protomer")),
        (("B", 170, "NH1"), (9, "OE2"), ("B:Arg170 – Glu9", "2.1 Å", "B-protomer")),
        (("A", 103, "NH2"), (40, "OE2"), ("A:Arg103 – Glu40", "2.5 Å", "A-protomer")),
    ]

    render_overview(TRACK / h1["structure_path"], h1["c3_perm"], ov_png)
    render_pocket(TRACK / h1["structure_path"], h1["c3_perm"], h1_bonds, p1_png)
    render_pocket(TRACK / h2["structure_path"], h2["c3_perm"], h2_bonds, p2_png)

    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(12.2, 5.75), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        3, 3, figure=fig,
        width_ratios=[1.0, 1.0, 1.0],
        height_ratios=[0.09, 1.00, 0.34],
        left=0.020, right=0.985, top=0.915, bottom=0.035,
        wspace=0.055, hspace=0.02,
    )

    # Shared top swatch legend across the figure
    legend_ax = fig.add_axes([0.02, 0.935, 0.96, 0.055], frameon=False)
    legend_ax.axis("off")
    swatch_handles = [
        Patch(facecolor="#0F4D92", edgecolor="none", label="TL1A Chain A"),
        Patch(facecolor="#2E8B57", edgecolor="none", label="TL1A Chain B"),
        Patch(facecolor="#64748B", edgecolor="none", label="Chain C (excluded)"),
        Patch(facecolor="#D97706", edgecolor="none", label="Minibinder (T02 / T11)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#882255", markersize=6.8, label="6× N133/N229"),
        Line2D([0], [0], color="#3C3489", lw=1.8, ls=(0, (2.4, 1.5)), label="Polar clamp / H-bond"),
    ]
    legend_ax.legend(
        handles=swatch_handles, loc="center left", ncol=6, frameon=False,
        fontsize=9.0, handlelength=1.25, columnspacing=1.15, handletextpad=0.40, borderaxespad=0.0,
    )

    panel_defs = [
        (
            "A",
            "Hero T02 trimer cleft pose",
            ov_png,
            "Metric                     Value",
            [
                ("4-oracle scores", "ESM 0.68 · Boltz 0.87 · AF2 0.85", "#0F4D92"),
                ("Chai-1 MSA ipSAE", "0.671 (3-seed trimer)", "#1E293B"),
                ("Chain C steric gap", "11.6 Å (≥ 2.5 Å gate)", "#009E73"),
                ("6× N-glycan & sol.", "11.5 Å min · Sol. 0.95", "#475569"),
            ],
        ),
        (
            "B",
            "T02 polar clamp (dr3de_L76_r10)",
            p1_png,
            "Target – Binder pair             Dist.",
            [(pair, f"{dist}  ({kind})", "#3C3489" if "salt" in kind else "#1E293B") for _, _, (pair, dist, kind) in h1_bonds],
        ),
        (
            "C",
            "Hero T11 A/B bridge (acc1_floor_S)",
            p2_png,
            "Target – Binder pair             Dist.",
            [(pair, f"{dist}  ({kind})", "#2E8B57" if "B-" in kind else "#0F4D92") for _, _, (pair, dist, kind) in h2_bonds],
        ),
    ]

    for col_idx, (letter, title, im_path, subhead, table_rows) in enumerate(panel_defs):
        # Row 0: Horizontally locked panel header
        ax_h = fig.add_subplot(gs[0, col_idx])
        ax_h.axis("off")
        ax_h.text(0.01, 0.22, letter, transform=ax_h.transAxes, fontsize=16.2, fontweight="bold", color=F4P["ink"], ha="left", va="baseline")
        ax_h.text(0.095, 0.22, title, transform=ax_h.transAxes, fontsize=11.8, fontweight="bold", color=F4P["ink"], ha="left", va="baseline")

        # Row 1: Crisp centered 3D render with zero occluding text boxes
        ax_m = fig.add_subplot(gs[1, col_idx])
        ax_m.imshow(_norm_square_image(im_path), interpolation="lanczos")
        ax_m.axis("off")

        # Row 2: Sleek architectural tabular callout strip below the 3D render
        ax_t = fig.add_subplot(gs[2, col_idx])
        ax_t.set_xlim(0.0, 1.0)
        ax_t.set_ylim(0.0, 1.0)
        ax_t.axis("off")
        ax_t.plot([0.02, 0.98], [0.96, 0.96], color="#CBD5E1", lw=1.0)
        ys = [0.76, 0.54, 0.32, 0.10]
        for (left_txt, right_txt, r_col), yr in zip(table_rows, ys):
            ax_t.text(0.03, yr, left_txt, fontsize=8.9, fontweight="bold", color=F4P["ink"], ha="left", va="center")
            ax_t.text(0.97, yr, right_txt, fontsize=8.9, fontweight="bold", color=r_col, ha="right", va="center")

    out_png = FIG_DIR / "fig2_tl1a_hero_atomic_binding.png"
    out_pdf = FIG_DIR / "fig2_tl1a_hero_atomic_binding.pdf"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_pdf, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[fig2] wrote {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
