#!/usr/bin/env python3
"""Opening figure: human IL-7Rα PDB selection and complex-state compatibility.

English labels only. No caption footer. Headless PyMOL ray for panel B.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/root/autodl-tmp/changjiang")
PANEL = ROOT / "runs/portfolio_nov30/multi_pdb_panel"
OUT = ROOT / "docs/figures"
METRICS = PANEL / "fig0_conformer_metrics.tsv"
SUPER = PANEL / "fig0_superposition.pdb"
RAY = PANEL / "fig0_pymol_ray.png"
STEM = "fig0_target_pdb_rationale"

CLASS_COLOR = {
    "apo": "#009E73",
    "il7_holo": "#0072B2",
    "tslp": "#CC79A7",
    "mab": "#E69F00",
    "antagonist": "#D55E00",
    "tmd": "#56B4E9",
}
CLASS_LABEL = {
    "apo": "Apo",
    "il7_holo": "IL-7 complex",
    "tslp": "TSLP ternary",
    "mab": "Antibody complex",
    "antagonist": "Antagonist complex",
}
FORBIDDEN = re.compile(
    r"5090|GPU|Grok|Astra|Codex|Cursor|Venus|NetSolP|Matwings|Asterfire|subagent|localhost",
    re.I,
)
CJK = re.compile(r"[\u4e00-\u9fff]")


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)


def panel_head(ax, letter: str, title: str) -> None:
    ax.text(
        -0.015, 1.12, letter, transform=ax.transAxes, fontsize=14,
        fontweight="bold", ha="left", va="bottom", clip_on=False,
    )
    ax.text(
        0.07, 1.12, title, transform=ax.transAxes, fontsize=9,
        ha="left", va="bottom", clip_on=False,
    )


def crop_ray(path: Path, pad: int = 36) -> None:
    import numpy as np
    from PIL import Image
    im = Image.open(path)
    arr = np.asarray(im)
    ink = arr[:, :, :3].min(axis=2) < 250
    ys, xs = np.where(ink)
    if xs.size == 0:
        raise RuntimeError("PyMOL ray is blank")
    x0 = max(int(xs.min()) - pad, 0)
    y0 = max(int(ys.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, arr.shape[1])
    y1 = min(int(ys.max()) + pad + 1, arr.shape[0])
    im.crop((x0, y0, x1, y1)).save(path)


def render_pymol() -> None:
    if os.environ.get("FIG0_SKIP_RAY") == "1" and RAY.exists() and RAY.stat().st_size > 10000:
        return
    if not SUPER.exists():
        raise RuntimeError(f"missing superposition {SUPER}")
    RAY.parent.mkdir(parents=True, exist_ok=True)
    pymol_py = r'''
import os
from pymol import cmd
cmd.reinitialize()
cmd.load(r"%s", "sup")
cmd.hide("everything", "all")
cmd.remove("hydro")
cmd.dss("all")
cmd.bg_color("white")
cmd.set("ray_opaque_background", 1)
cmd.set("ray_trace_mode", 1)
cmd.set("ray_trace_gain", 0.008)
cmd.set("orthoscopic", 1)
cmd.set("depth_cue", 0)
cmd.set("fog", 0)
cmd.set("antialias", 2)
cmd.set("cartoon_fancy_helices", 1)
cmd.set("cartoon_smooth_loops", 1)
cmd.set("cartoon_loop_radius", 0.25)
cmd.set("cartoon_rect_length", 1.35)
cmd.set("cartoon_oval_length", 1.15)
cmd.set("stick_radius", 0.16)
cmd.set("sphere_scale", 0.28)
cmd.set_color("apo", [0.000, 0.620, 0.451])
cmd.set_color("apob", [0.835, 0.369, 0.000])
cmd.set_color("holo", [0.000, 0.447, 0.698])
cmd.set_color("ant", [0.902, 0.624, 0.000])
cmd.set_color("tslp", [0.800, 0.475, 0.655])
cmd.set_color("lig", [0.75, 0.75, 0.75])
rec = "chain A+E+B+C+D"
cmd.show("cartoon", rec)
cmd.color("apo", "chain A")
cmd.color("apob", "chain E")
cmd.color("holo", "chain B")
cmd.color("ant", "chain C")
cmd.color("tslp", "chain D")
cmd.set("cartoon_transparency", 0.40, "chain E+B+C+D")
cmd.show("cartoon", "chain L+M")
cmd.hide("everything", "chain N")
cmd.color("0x9ECAE1", "chain L")
cmd.color("0xF6C48A", "chain M")
cmd.set("cartoon_transparency", 0.45, "chain L+M")
hot = "chain A+E+B and resi 58+80+139 and not name N+C+O"
cmd.show("sticks", hot)
cmd.show("spheres", rec + " and resi 58+80+139 and name CA")
cmd.set("sphere_scale", 0.34)
cmd.color("yellow", rec + " and resi 58 and name CA")
cmd.color("0xE69F00", rec + " and resi 80 and name CA")
cmd.color("magenta", rec + " and resi 139 and name CA")
cmd.viewport(3200, 1742)
cmd.orient("chain A and resi 58+80+139")
cmd.turn("y", 80)
cmd.turn("x", -8)
view = "(chain A+B+E and resi 40-160) or chain L or chain M"
cmd.center(view)
cmd.zoom(view, 3)
cmd.png(r"%s", width=3200, height=1742, dpi=300, ray=1)
''' % (SUPER, RAY)
    script = PANEL / "_fig0_pymol_render.py"
    script.write_text(pymol_py)
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    subprocess.check_call(["/root/miniconda3/bin/python", str(script)], env=env)
    if not RAY.exists() or RAY.stat().st_size < 10000:
        raise RuntimeError("PyMOL ray failed")
    crop_ray(RAY)


def short_label(row) -> str:
    return f"{row.pdb_id} {row.il7ra_chain}"


def draw(metrics: pd.DataFrame) -> None:
    configure()
    fig = plt.figure(figsize=(14.2, 8.2))
    gs = fig.add_gridspec(2, 2, left=0.055, right=0.985, top=0.88, bottom=0.11, wspace=0.30, hspace=0.52)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    xray = metrics[metrics["klass"] != "tmd"].copy()
    xray = xray[xray["pdb_id"] != "3DI3_WT_I66"]
    # Panel A — one point per chain. Coverage sets area.
    for _, row in xray.iterrows():
        if not np.isfinite(row["resolution_A"]) or not np.isfinite(row["mean_bfactor_epitope16"]):
            continue
        cov = float(row["d1d2_coverage_frac"])
        size = 55 + 260 * cov
        edge = "black" if (row["pdb_id"] == "3UP1" and row["il7ra_chain"] == "A") else "white"
        lw = 1.1 if edge == "black" else 0.4
        ax_a.scatter(
            row["resolution_A"], row["mean_bfactor_epitope16"],
            s=size, c=CLASS_COLOR[row["klass"]], edgecolors=edge, linewidths=lw,
            zorder=3 if edge == "black" else 2, alpha=0.95,
        )
    callouts = [
        ("3UP1", "A", "3UP1 A", 2.30, 28),
        ("5J11", "B", "5J11 B", 2.36, 102),
        ("3DI2", "B", "3DI2", 2.78, 24),
        ("3DI3", "B", "3DI3 B", 2.52, 52),
        ("6P50", "C", "6P50 C", 2.52, 118),
        ("6P67", "K", "6P67", 2.52, 158),
    ]
    # 7OPB (three chains) and 3UP1 B sit on top of each other at 2.14–2.15 Å.
    ax_a.plot([2.188, 2.188], [47.0, 65.0], color="#555555", lw=0.5, zorder=1)
    ax_a.plot([2.188, 2.210], [47.0, 47.0], color="#555555", lw=0.5, zorder=1)
    ax_a.plot([2.188, 2.210], [65.0, 65.0], color="#555555", lw=0.5, zorder=1)
    ax_a.text(2.222, 56.0, "7OPB\n3UP1 B", fontsize=6.5, ha="left", va="center", linespacing=0.95)
    for pdb, chain, text, tx, ty in callouts:
        hit = xray[(xray["pdb_id"] == pdb) & (xray["il7ra_chain"] == chain)]
        if hit.empty:
            continue
        row = hit.iloc[0]
        ax_a.annotate(
            text,
            (row["resolution_A"], row["mean_bfactor_epitope16"]),
            xytext=(tx, ty), textcoords="data",
            fontsize=6.5, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.45),
        )
    ax_a.set_xlabel("Resolution (Å)")
    ax_a.set_ylabel(r"Mean epitope-16 C$\alpha$ B-factor (Å$^2$)")
    ax_a.set_xlim(2.02, 3.08)
    ax_a.set_ylim(15, 215)
    ax_a.text(
        0.34, 0.97,
        "9XEA (2026): NMR transmembrane\ndimer, no ECD, not plotted",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", linewidth=0.4),
    )
    class_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CLASS_COLOR[k], markeredgecolor="white",
               markersize=6.5, label=CLASS_LABEL[k])
        for k in ("apo", "il7_holo", "tslp", "antagonist", "mab")
    ]
    class_handles.extend([
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#BDBDBD", markeredgecolor="white",
               markersize=5.0, label="D1+D2 coverage 50%"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#BDBDBD", markeredgecolor="white",
               markersize=8.0, label="D1+D2 coverage 100%"),
    ])
    ax_a.legend(handles=class_handles, loc="upper left", frameon=False, borderaxespad=0.15, labelspacing=0.22)
    despine(ax_a)
    panel_head(ax_a, "A", "Structural quality of human IL-7Rα")

    # Panel B
    img = plt.imread(RAY)
    ax_b.imshow(img, aspect="auto")
    ax_b.set_axis_off()
    proxy = [
        Patch(facecolor="#009E73", edgecolor="none", label="3UP1 chain A, apo"),
        Patch(facecolor="#D55E00", edgecolor="none", label="3UP1 chain B, apo"),
        Patch(facecolor="#0072B2", edgecolor="none", label="3DI3 chain B, IL-7"),
        Patch(facecolor="#E69F00", edgecolor="none", label="7OPB chain A, antagonist"),
        Patch(facecolor="#CC79A7", edgecolor="none", label="5J11 chain B, TSLP"),
        Patch(facecolor="#9ECAE1", edgecolor="none", label="IL-7, transparent"),
        Patch(facecolor="#F6C48A", edgecolor="none", label="Antagonist, transparent"),
    ]
    proxy.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="#F0E442",
                        markeredgecolor="none", markersize=5, label="Spheres: Val58, Leu80, Tyr139"))
    pos = ax_b.get_position()
    gap = 0.098
    avail_h = pos.height - gap
    avail_w = pos.width
    img_aspect = img.shape[1] / float(img.shape[0])
    if avail_w / avail_h > img_aspect:
        new_h = avail_h
        new_w = avail_h * img_aspect
    else:
        new_w = avail_w
        new_h = avail_w / img_aspect
    x_off = pos.x0 + max(0.0, (avail_w - new_w) / 2.0)
    ax_b.set_position([x_off, pos.y0, new_w, new_h])
    fig.text(
        pos.x0 - 0.004, pos.y1 + 0.004, "B", fontsize=14, fontweight="bold",
        ha="left", va="bottom",
    )
    fig.text(
        pos.x0 + 0.018, pos.y1 + 0.006, "D2 superposition: apo versus liganded states",
        fontsize=9, ha="left", va="bottom",
    )
    fig.legend(
        handles=proxy, loc="lower left",
        bbox_to_anchor=(pos.x0, pos.y0 + new_h + 0.016),
        bbox_transform=fig.transFigure, frameon=False, ncol=4, fontsize=5.6,
        handlelength=0.8, labelspacing=0.15, columnspacing=0.65, handletextpad=0.3,
        borderaxespad=0.0,
    )

    # Panel C
    heat = metrics[metrics["panel_c"] == 1].copy()
    order = [
        "3UP1_A", "3UP1_B", "3DI2_B", "3DI2_D", "3DI3_B", "5J11_B",
        "7OPB_A", "7OPB_B", "7OPB_C", "6P50_C", "6P67_G", "6P67_I", "6P67_J", "6P67_K",
    ]
    heat["conformer"] = pd.Categorical(heat["conformer"], categories=order, ordered=True)
    heat = heat.sort_values("conformer")
    cols = ["epi_rmsd_vs_3up1_a", "val58_shift", "leu80_shift", "tyr139_shift"]
    mat = heat[cols].to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("shift", ["#F7F7F7", "#56B4E9", "#0072B2", "#D55E00"])
    cmap.set_bad("#E6E6E6")
    masked = np.ma.masked_invalid(mat)
    im = ax_c.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=4.0, interpolation="nearest")
    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(["Epitope-16\nRMSD", "Val58", "Leu80", "Tyr139"])
    ax_c.set_yticks(range(len(heat)))
    ylabels = [f"{r.pdb_id} {r.il7ra_chain}" for r in heat.itertuples()]
    ax_c.set_yticklabels(ylabels)
    for tick, klass in zip(ax_c.get_yticklabels(), heat["klass"]):
        tick.set_color(CLASS_COLOR.get(klass, "#222222"))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text = "n.d." if not np.isfinite(val) else f"{val:.2f}"
            tone = "#222222" if (not np.isfinite(val) or val < 2.2) else "white"
            ax_c.text(j, i, text, ha="center", va="center", fontsize=6.2, color=tone)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.02)
    cbar.set_label(r"C$\alpha$ distance vs 3UP1 chain A (Å)", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5, width=0.5, length=2.5)
    cbar.outline.set_linewidth(0.4)
    ax_c.tick_params(length=0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    panel_head(ax_c, "C", "Epitope plasticity versus apo chain A")

    # Panel D
    show = metrics[metrics["panel_d"] == 1].copy()
    d_order = ["3UP1_A", "3UP1_B", "3DI2_B", "3DI3_B", "5J11_B", "7OPB_A", "6P50_C", "6P67_G"]
    show["conformer"] = pd.Categorical(show["conformer"], categories=d_order, ordered=True)
    show = show.sort_values("conformer")
    x = np.arange(len(show))
    width = 0.18
    series = [
        ("mean_epi_contact_frac", "#0072B2", "Epitope-16 contacts"),
        ("mean_hotspot_frac", "#E69F00", "Hotspot coverage"),
        ("frac_nag_clear", "#009E73", "NAG clearance ≥ 4 Å"),
        ("frac_clash_free", "#333333", "Clash-free"),
    ]
    for i, (col, color, _lab) in enumerate(series):
        vals = show[col].to_numpy(dtype=float)
        bars = ax_d.bar(
            x + (i - 1.5) * width, vals, width=width, color=color,
            edgecolor="white", linewidth=0.3, zorder=2,
        )
        if col == "frac_nag_clear":
            for bar, src in zip(bars, show["nag_source"]):
                if src == "transplanted":
                    bar.set_hatch("///")
                    bar.set_edgecolor("#0B6A4A")
                    bar.set_linewidth(0.4)
    ax_d.set_xticks(x)
    xt = []
    for row in show.itertuples():
        tag = {
            "apo": "apo",
            "il7_holo": "IL-7",
            "tslp": "TSLP",
            "antagonist": "antagonist",
            "mab": "mAb",
        }[row.klass]
        extra = "\nD1 only" if row.conformer == "6P50_C" else f"\n{tag}"
        xt.append(f"{row.pdb_id} {row.il7ra_chain}{extra}")
    ax_d.set_xticklabels(xt, fontsize=6.4)
    ax_d.set_ylim(0, 1.48)
    ax_d.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_ylabel("Fraction of Top-20 designs")
    ax_d.axhline(1.0, color="#DDDDDD", lw=0.5, zorder=0)
    handles = [
        Patch(facecolor=color, edgecolor="white", label=lab) for _c, color, lab in series
    ]
    handles.append(Patch(facecolor="#009E73", edgecolor="#0B6A4A", hatch="///", label="NAG from 3DI3 model"))
    ax_d.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99),
        frameon=False, ncol=3, labelspacing=0.18, columnspacing=0.7, borderaxespad=0.0,
    )
    despine(ax_d)
    panel_head(ax_d, "D", "Top-20 fit on apo and complex states")

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{STEM}.png"
    pdf = OUT / f"{STEM}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def assert_figure(png: Path, pdf: Path) -> None:
    # Extract PDF text operators. Matplotlib Type 42 embeds the strings.
    raw = pdf.read_bytes()
    # Keep a readable slice of literal strings.
    text = raw.decode("latin1", errors="ignore")
    if CJK.search(text):
        raise RuntimeError("CJK characters found in the PDF")
    if FORBIDDEN.search(text):
        raise RuntimeError(f"forbidden token in PDF: {FORBIDDEN.search(text).group(0)}")
    if png.stat().st_size < 50_000 or pdf.stat().st_size < 20_000:
        raise RuntimeError("figure file is unexpectedly small")
    # Canvas is 14.2 x 8.2 in at 300 dpi.
    import struct
    blob = png.read_bytes()
    width, height = struct.unpack(">II", blob[16:24])
    expect = (int(round(14.2 * 300)), int(round(8.2 * 300)))
    if (width, height) != expect:
        raise RuntimeError(f"PNG size {(width, height)} != {expect}")


def main() -> None:
    metrics = pd.read_csv(METRICS, sep="\t")
    render_pymol()
    png, pdf = draw(metrics)
    assert_figure(png, pdf)
    print(f"PNG {png} bytes={png.stat().st_size}")
    print(f"PDF {pdf} bytes={pdf.stat().st_size}")
    print(f"RAY {RAY} bytes={RAY.stat().st_size}")


if __name__ == "__main__":
    main()
