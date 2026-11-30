#!/root/miniconda3/bin/python
"""Figure 2 for Track 5 (TL1A): Atomic binding & trimer cleft engagement of TL1A Heroes.

Uses PyMOL gallery_glass shader (ray_trace_mode=0) on ESMFold2 trimer CIFs
oriented into crystal (A, B, C) frame via c3_perm:
  Panel A: Full trimer overview of Hero 1 (tl1a_tri_px2_dr3de_L76_rank10) showing
           A/B inter-protomer cleft occupancy, Chain C clearance (11.64 A), and 6x N133/N229.
  Panel B: Cutaway atomic pocket of Hero 1 (A:R103, A:E241, A:Y238, A:D232 polar clamps).
  Panel C: Cutaway atomic pocket of Hero 2 (tl1a_px_acc1_floor_S_rank6 bridging A:N207/R103/R156
           and B:R170 across the A/B dimer interface).
Pure English labels, zero footer, 300 dpi PNG + PDF.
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

MASTER_CSV = TRACK / "runs" / "02_esmfold2_official" / "master_trimer_ranked.csv"
FIG_DIR = TRACK / "figures"
RENDER_DIR = FIG_DIR / "_renders"


def hex_rgb(hx: str) -> list[float]:
    hx = hx.lstrip("#")
    return [int(hx[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


def setup_glass_studio() -> None:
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
        img.crop((max(0, xs[0]-pad), max(0, ys[0]-pad), min(arr.shape[1], xs[-1]+pad), min(arr.shape[0], ys[-1]+pad))).save(path, dpi=(300, 300))


def load_hero_trimer(cif_path: Path, perm: str) -> None:
    cmd.reinitialize()
    setup_glass_studio()
    cmd.load(str(cif_path), "mol")
    # perm[0]->A, perm[1]->B, perm[2]->C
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
    for ch, sc, cc, tr in (("A", "cA_surf", "cA_cart", 0.68), ("B", "cB_surf", "cB_cart", 0.68),
                           ("C", "cC_surf", "cC_cart", 0.78), ("D", "b_surf", "b_cart", 0.56)):
        sel = f"mol and chain {ch}"
        cmd.set("surface_color", sc, sel)
        cmd.set("cartoon_color", cc, sel)
        cmd.set("transparency", tr, sel)


def render_overview(cif_path: Path, perm: str, out_png: Path) -> None:
    load_hero_trimer(cif_path, perm)
    # 61->133 (62), 158->229 on Leu72-251 numbering (cif 1..180)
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
    """bonds: list of ((t_chain, u_resi, t_atom), (b_resi, b_atom), label_str)."""
    load_hero_trimer(cif_path, perm)
    cmd.set("transparency", 0.78, "mol and chain A+B+D")
    cmd.set("transparency", 0.88, "mol and chain C")

    t_sels, b_sels = [], []
    all_pts = []
    for idx, ((tc, uresi, ta), (bresi, ba), _) in enumerate(bonds):
        c_resi = int(uresi) - 71  # Leu72 == resi 1 in ESMFold2 CIF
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
        for pt in (cmd.get_coords(sa), cmd.get_coords(sb)):
            if pt is not None and len(pt):
                all_pts.append(pt[0])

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


def main() -> None:
    master = {r["design_id"]: r for r in csv.DictReader(MASTER_CSV.open())}
    h1 = master["tl1a_tri_px2_dr3de_L76_rank10"]
    h2 = master["tl1a_px_acc1_floor_S_rank6"]

    ov_png = RENDER_DIR / "hero1_overview.png"
    p1_png = RENDER_DIR / "hero1_pocket.png"
    p2_png = RENDER_DIR / "hero2_pocket.png"

    h1_bonds = [
        (("A", 103, "NH1"), (20, "OD1"), "A:Arg103 - D:Asp20 (2.0 \u00c5)"),
        (("A", 241, "OE2"), (50, "NH2"), "A:Glu241 - D:Arg50 (2.5 \u00c5)"),
        (("A", 232, "OD2"), (8, "NH1"), "A:Asp232 - D:Arg8 (2.1 \u00c5)"),
        (("A", 238, "OH"), (16, "OD1"), "A:Tyr238 - D:Asp16 (2.5 \u00c5)"),
        (("A", 159, "OG1"), (72, "NH2"), "A:Thr159 - D:Arg72 (2.4 \u00c5)"),
    ]
    h2_bonds = [
        (("A", 207, "OD1"), (14, "OE1"), "A:Asn207 - D:Glu14 (2.1 \u00c5)"),
        (("B", 170, "NH2"), (13, "OE1"), "B:Arg170 - D:Glu13 (2.1 \u00c5)"),
        (("B", 170, "NH1"), (9, "OE2"), "B:Arg170 - D:Glu9 (2.1 \u00c5)"),
        (("A", 103, "NH2"), (40, "OE2"), "A:Arg103 - D:Glu40 (2.5 \u00c5)"),
        (("A", 156, "NH2"), (14, "OE1"), "A:Arg156 - D:Glu14 (2.8 \u00c5)"),
    ]

    render_overview(TRACK / h1["structure_path"], h1["c3_perm"], ov_png)
    render_pocket(TRACK / h1["structure_path"], h1["c3_perm"], h1_bonds, p1_png)
    render_pocket(TRACK / h2["structure_path"], h2["c3_perm"], h2_bonds, p2_png)

    f4p_style.apply_f4p_style()
    fig = plt.figure(figsize=(16.5, 6.2), dpi=300)
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.0], wspace=0.08)

    panels = [
        (ov_png, "A   TL1A Trimer Pose: dr3de_L76_rank10",
         "ESMFold2 ipSAE 0.682 | Boltz-2 0.868 | Chai-1 0.671 | AF2-IG ipTM 0.851\nChain C clearance 11.64 \u00c5 | 6x N-glycan min 11.45 \u00c5 | Solubility 0.951"),
        (p1_png, "B   Inter-Protomer Cleft Clamp (Hero 1)",
         "\n".join(x[2] for x in h1_bonds[:4])),
        (p2_png, "C   Dual-Chain Bridging: acc1_floor_S_rank6",
         "ESM 0.551 | Boltz-2 0.847 | Chai-1 0.648 | AF2-IG ipTM 0.818\n" + "\n".join(x[2] for x in h2_bonds[:3])),
    ]
    for i, (im_path, title, box_txt) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(Image.open(im_path))
        ax.set_ylim(ax.get_ylim()[0] * 1.18, -10)
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=8)
        ax.text(0.02, 0.01, box_txt, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", alpha=0.95))

    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.03)
    out_png = FIG_DIR / "fig2_tl1a_hero_atomic_binding.png"
    out_pdf = FIG_DIR / "fig2_tl1a_hero_atomic_binding.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig2] wrote {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
