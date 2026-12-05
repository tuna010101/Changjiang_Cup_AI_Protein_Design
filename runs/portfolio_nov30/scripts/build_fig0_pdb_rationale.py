#!/usr/bin/env python3
"""Figure S1 (supp_fig1_target_pdb_rationale) — Structural comparison of
experimental human IL-7Rα conformations and template selection rationale.

Follows the shared F4P / Nature house style (f4p_style.py) matching Main Figures 1–4:
- Pure white canvas, inline baseline-aligned bold panel letters + titles,
  Studio-PyMOL ambient-occlusion shading (ray_trace_mode = 0, no jagged outlines),
  high-contrast slate/navy/emerald/plum/amber palette, editable Type 42 PDF fonts.
"""
from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

ROOT = Path("/root/autodl-tmp/changjiang")
PANEL = ROOT / "runs/portfolio_nov30/multi_pdb_panel"
OUT = ROOT / "docs/figures/supplementary"
METRICS = PANEL / "fig0_conformer_metrics.tsv"
SUPER = PANEL / "fig0_superposition.pdb"
RAY = PANEL / "supp_fig1_pymol_ray.png"
STEM = "supp_fig1_target_pdb_rationale"

FIG_W, FIG_H = 12.2, 8.2

CLASS_COLOR = {
    "apo": "#009E73",         # emerald-teal
    "il7_holo": "#0F4D92",    # anchor deep navy
    "tslp": "#8856A7",        # muted plum
    "antagonist": "#D95F02",  # warm cinnabar-amber
    "mab": "#64748B",         # cool slate (high contrast)
    "tmd": "#4DBBD5",
}
CLASS_LABEL = {
    "il7_holo": "IL-7 complex",
    "apo": "Apo (unbound)",
    "tslp": "TSLP ternary",
    "antagonist": "Antagonist binder",
    "mab": "Antibody complex",
}

FORBIDDEN = re.compile(
    r"5090|GPU|Grok|Astra|Codex|Cursor|Venus|NetSolP|Matwings|Asterfire|subagent|localhost",
    re.I,
)
CJK = re.compile(r"[\u4e00-\u9fff]")


def configure() -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.labelsize": 11.4,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.linewidth": 1.15,
            "grid.color": "#E2E8F0",
            "grid.alpha": 0.65,
            "grid.linewidth": 0.65,
        }
    )


def despine(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"])
    ax.grid(grid, color="#E2E8F0", alpha=0.65, linewidth=0.65, zorder=0)


def panel_head(ax, letter: str, title: str, y: float = 1.08) -> None:
    ax.text(
        -0.085, y, letter,
        transform=ax.transAxes, fontsize=16.5, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )
    ax.text(
        -0.015, y, title,
        transform=ax.transAxes, fontsize=12.6, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )


def render_pymol() -> None:
    if os.environ.get("FIG0_SKIP_RAY") == "1" and RAY.exists() and RAY.stat().st_size > 10000:
        return
    if not SUPER.exists():
        raise RuntimeError(f"missing superposition {SUPER}")
    RAY.parent.mkdir(parents=True, exist_ok=True)
    pymol_py = f'''
import sys
sys.path.insert(0, r"{SCRIPT_DIR}")
from pymol import cmd
import f4p_style

cmd.reinitialize()
cmd.load(r"{SUPER}", "sup")
cmd.hide("everything", "all")
cmd.remove("hydro")
cmd.dss("all")
f4p_style.apply_studio_pymol_style(cmd, surface_transparency=0.45)

cmd.set("cartoon_fancy_helices", 1)
cmd.set("cartoon_smooth_loops", 1)
cmd.set("cartoon_loop_radius", 0.24)
cmd.set("cartoon_oval_length", 1.25)
cmd.set("cartoon_oval_width", 0.28)
cmd.set("stick_radius", 0.18)

cmd.set_color("c_apo_a", [0.000, 0.620, 0.451])     # #009E73
cmd.set_color("c_apo_b", [0.851, 0.373, 0.008])     # #D95F02
cmd.set_color("c_holo",  [0.059, 0.302, 0.573])     # #0F4D92
cmd.set_color("c_ant",   [0.851, 0.510, 0.169])     # #D9822B
cmd.set_color("c_tslp",  [0.533, 0.337, 0.655])     # #8856A7
cmd.set_color("c_lig1",  [0.730, 0.820, 0.910])
cmd.set_color("c_lig2",  [0.910, 0.820, 0.720])
cmd.set_color("c_hot",   [0.902, 0.624, 0.000])

rec = "chain A+E+B+C+D"
cmd.show("cartoon", rec)
cmd.color("c_apo_a", "chain A")
cmd.color("c_apo_b", "chain E")
cmd.color("c_holo",  "chain B")
cmd.color("c_ant",   "chain C")
cmd.color("c_tslp",  "chain D")
cmd.set("cartoon_transparency", 0.0, "chain B")
cmd.set("cartoon_transparency", 0.32, "chain A+E+C+D")

cmd.show("cartoon", "chain L+M")
cmd.hide("everything", "chain N")
cmd.color("c_lig1", "chain L")
cmd.color("c_lig2", "chain M")
cmd.set("cartoon_transparency", 0.52, "chain L+M")

hot = "chain B and resi 58+80+139 and not name N+C+O"
cmd.show("sticks", hot)
cmd.color("c_hot", hot)
cmd.show("spheres", "chain B and resi 58+80+139 and name CA")
cmd.set("sphere_scale", 0.42, "chain B and resi 58+80+139 and name CA")
cmd.color("c_hot", "chain B and resi 58+80+139 and name CA")

cmd.viewport(2800, 1560)
cmd.orient("chain A and resi 58+80+139")
cmd.turn("y", 80)
cmd.turn("x", -8)
view = "(chain A+B+E and resi 35-168) or chain L or chain M"
cmd.center(view)
cmd.zoom(view, 2.2)
cmd.png(r"{RAY}", width=2800, height=1560, dpi=300, ray=1)
f4p_style.tight_crop_png(r"{RAY}", pad=16, white_thresh=250)
'''
    script = PANEL / "_supp_fig1_pymol_render.py"
    script.write_text(pymol_py)
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    py_exe = "/root/miniconda3/envs/pymol-render/bin/python"
    if not Path(py_exe).exists():
        py_exe = "/root/miniconda3/bin/python3"
    subprocess.check_call([py_exe, str(script)], env=env)
    if not RAY.exists() or RAY.stat().st_size < 10000:
        raise RuntimeError("PyMOL ray failed")


def draw(metrics: pd.DataFrame) -> tuple[Path, Path]:
    configure()
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.02, 1.08],
        height_ratios=[1.0, 1.06],
        left=0.072, right=0.982, top=0.915, bottom=0.088,
        wspace=0.29, hspace=0.42,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ------------------------------------------------------------------
    # Panel A — Crystal quality & template choice
    # ------------------------------------------------------------------
    xray = metrics[(metrics["klass"] != "tmd") & (metrics["pdb_id"] != "3DI3_WT_I66")].copy()
    despine(ax_a, grid=True)

    for _, row in xray.iterrows():
        if not np.isfinite(row["resolution_A"]) or not np.isfinite(row["mean_bfactor_epitope16"]):
            continue
        cov = float(row["d1d2_coverage_frac"])
        size = 65 + 235 * cov
        is_tpl = (row["pdb_id"] == "3DI3" and row["il7ra_chain"] == "B")
        is_ref = (row["pdb_id"] == "3UP1" and row["il7ra_chain"] == "A")
        if is_tpl:
            ax_a.scatter(
                row["resolution_A"], row["mean_bfactor_epitope16"],
                s=size * 1.65, facecolors="none", edgecolors="#E69F00",
                linewidths=2.2, zorder=4,
            )
        edge = F4P["ink"] if (is_tpl or is_ref) else "white"
        lw = 1.35 if (is_tpl or is_ref) else 0.75
        ax_a.scatter(
            row["resolution_A"], row["mean_bfactor_epitope16"],
            s=size, c=CLASS_COLOR[row["klass"]], edgecolors=edge, linewidths=lw,
            zorder=5 if is_tpl else 3, alpha=0.94,
        )

    # Clean bracket for 7OPB A-C / 3UP1 B cluster
    ax_a.plot([2.185, 2.185], [46.5, 64.5], color="#64748B", lw=0.95, zorder=2)
    ax_a.plot([2.170, 2.185], [46.5, 46.5], color="#64748B", lw=0.95, zorder=2)
    ax_a.plot([2.170, 2.185], [64.5, 64.5], color="#64748B", lw=0.95, zorder=2)
    ax_a.text(2.202, 55.5, "7OPB A–C /\n3UP1 B", fontsize=8.8, color=F4P["ink"], ha="left", va="center", linespacing=1.08)

    callouts = [
        ("3UP1", "A", "3UP1 A (apo ref.)", 2.28, 25.0, F4P["ink"], False),
        ("5J11", "B", "5J11 B", 2.33, 103.0, F4P["ink"], False),
        ("3DI2", "B", "3DI2 B/D", 2.75, 24.0, F4P["ink"], False),
        ("3DI3", "B", "3DI3 B (template)", 2.50, 68.5, "#0F4D92", True),
        ("6P50", "C", "6P50 C (D1)", 2.48, 114.0, F4P["ink"], False),
        ("6P67", "K", "6P67 G–K", 2.53, 168.0, F4P["ink"], False),
    ]
    for pdb, chain, text, tx, ty, col, is_box in callouts:
        hit = xray[(xray["pdb_id"] == pdb) & (xray["il7ra_chain"] == chain)]
        if hit.empty:
            continue
        row = hit.iloc[0]
        bbox_kw = (
            dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#0F4D92", linewidth=0.9)
            if is_box else None
        )
        ax_a.annotate(
            text,
            (float(row["resolution_A"]), float(row["mean_bfactor_epitope16"])),
            xytext=(tx, ty), textcoords="data",
            fontsize=8.9, fontweight="bold", color=col,
            ha="left" if tx >= float(row["resolution_A"]) else "center", va="center",
            bbox=bbox_kw,
            arrowprops=dict(arrowstyle="-", color="#0F4D92" if is_box else "#64748B", lw=0.9, shrinkA=3, shrinkB=4),
            zorder=6,
        )

    ax_a.set_xlabel("Crystal resolution (Å)")
    ax_a.set_ylabel("Mean epitope Cα B-factor (Å²)")
    ax_a.set_xlim(2.03, 3.06)
    ax_a.set_ylim(10, 224)

    class_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CLASS_COLOR[k],
               markeredgecolor="white", markersize=7.4, label=CLASS_LABEL[k])
        for k in ("il7_holo", "apo", "tslp", "antagonist", "mab")
    ]
    class_handles.extend([
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94A3B8",
               markeredgecolor="white", markersize=5.2, label="D1 only (47%)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94A3B8",
               markeredgecolor="white", markersize=8.4, label="Full D1+D2 (100%)"),
    ])
    ax_a.legend(
        handles=class_handles, loc="upper left", frameon=False,
        borderaxespad=0.15, labelspacing=0.24, handletextpad=0.35, fontsize=8.4,
    )
    ax_a.text(
        0.985, 0.965, "9XEA: NMR TM dimer (res. 236–266)",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=8.3,
        color="#475569", style="italic",
    )
    panel_head(ax_a, "A", "Crystal quality & template choice")

    # ------------------------------------------------------------------
    # Panel B — Studio-PyMOL D2 superposition
    # ------------------------------------------------------------------
    img = plt.imread(RAY)
    ax_b.set_axis_off()
    panel_head(ax_b, "B", "D2-aligned conformational ensemble")

    # Reserve top strip inside ax_b for clean 2-row color key and bottom strip for domain labels
    ih, iw = img.shape[:2]
    ax_b.imshow(img, interpolation="lanczos")
    ax_b.set_xlim(-iw * 0.03, iw * 1.03)
    ax_b.set_ylim(ih * 1.14, -ih * 0.22)

    proxy = [
        Patch(facecolor="#0F4D92", edgecolor="none", label="3DI3 B (IL-7, template)"),
        Patch(facecolor="#009E73", edgecolor="none", label="3UP1 A (apo)"),
        Patch(facecolor="#D95F02", edgecolor="none", label="3UP1 B (apo)"),
        Patch(facecolor="#D9822B", edgecolor="none", label="7OPB A (binder)"),
        Patch(facecolor="#8856A7", edgecolor="none", label="5J11 B (TSLP)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#E69F00",
               markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=6.8,
               label="Val58 / Leu80 / Tyr139"),
    ]
    ax_b.legend(
        handles=proxy, loc="upper center", bbox_to_anchor=(0.50, 1.02),
        frameon=False, ncol=3, fontsize=8.5, handlelength=1.1,
        labelspacing=0.30, columnspacing=0.85, handletextpad=0.38, borderaxespad=0.0,
    )
    # Clean anatomical callouts below the structure
    ax_b.text(
        iw * 0.18, ih * 1.04, "Bound ligand",
        fontsize=9.4, fontweight="bold", color="#475569", ha="center", va="top",
    )
    ax_b.text(
        iw * 0.73, ih * 1.04, "D1–D2 ectodomain",
        fontsize=9.4, fontweight="bold", color="#0F4D92", ha="center", va="top",
    )

    # ------------------------------------------------------------------
    # Panel C — Epitope plasticity matrix vs. apo 3UP1 A
    # ------------------------------------------------------------------
    heat = metrics[metrics["panel_c"] == 1].copy()
    order = [
        "3UP1_A", "3UP1_B", "3DI2_B", "3DI2_D", "3DI3_B", "5J11_B",
        "7OPB_A", "7OPB_B", "7OPB_C", "6P50_C", "6P67_G", "6P67_I", "6P67_J", "6P67_K",
    ]
    heat["conformer"] = pd.Categorical(heat["conformer"], categories=order, ordered=True)
    heat = heat.sort_values("conformer").reset_index(drop=True)
    cols = ["epi_rmsd_vs_3up1_a", "val58_shift", "leu80_shift", "tyr139_shift"]
    mat = heat[cols].to_numpy(dtype=float)

    cmap = LinearSegmentedColormap.from_list(
        "f4p_shift",
        [
            (0.00, "#F8FAFC"),
            (0.18, "#D6E6F4"),
            (0.42, "#5B9BD5"),
            (0.65, "#0F4D92"),
            (1.00, "#B64342"),
        ],
    )
    cmap.set_bad("#EEF2F6")
    masked = np.ma.masked_invalid(mat)
    im = ax_c.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=4.0, interpolation="nearest")

    # Crisp white cell gridlines
    ax_c.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(heat), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax_c.grid(which="major", visible=False)
    ax_c.tick_params(which="minor", bottom=False, left=False)

    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(["Epitope\nRMSD", "Val58\nshift", "Leu80\nshift", "Tyr139\nshift"], fontsize=9.4, fontweight="bold")
    ax_c.set_yticks(range(len(heat)))

    ylabels = []
    tpl_row_idx = -1
    for row_i, r in enumerate(heat.itertuples()):
        lbl = f"{r.pdb_id} {r.il7ra_chain}"
        if r.conformer == "3DI3_B":
            lbl = "3DI3 B *"
            tpl_row_idx = row_i
        ylabels.append(lbl)
    ax_c.set_yticklabels(ylabels, fontsize=8.9, fontweight="normal")
    ax_c.tick_params(axis="y", pad=12, length=0)
    ax_c.tick_params(axis="x", length=0, pad=5)

    for idx_row, r in enumerate(heat.itertuples()):
        is_tpl = (r.conformer == "3DI3_B")
        ax_c.get_yticklabels()[idx_row].set_color("#0F4D92" if is_tpl else F4P["ink"])
        ax_c.get_yticklabels()[idx_row].set_fontweight("bold" if is_tpl else "normal")
        # Colored state dot in left margin
        ax_c.scatter(
            [-0.64], [idx_row], s=36, color=CLASS_COLOR[r.klass],
            edgecolors="none", clip_on=False, zorder=6,
        )
        if is_tpl:
            ax_c.add_patch(
                Rectangle((-0.5, idx_row - 0.5), 4.0, 1.0, fill=False, edgecolor="#0F4D92", linewidth=1.8, zorder=5)
            )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text = "n.d." if not np.isfinite(val) else f"{val:.2f}"
            tone = "#475569" if not np.isfinite(val) else (F4P["ink"] if val < 1.65 else "white")
            wt = "bold" if (i == tpl_row_idx or (np.isfinite(val) and val >= 2.0)) else "normal"
            ax_c.text(j, i, text, ha="center", va="center", fontsize=8.6, fontweight=wt, color=tone, zorder=4)

    cbar = fig.colorbar(im, ax=ax_c, fraction=0.044, pad=0.026)
    cbar.set_label("Cα shift vs. apo 3UP1 A (Å)", fontsize=10.2)
    cbar.ax.tick_params(labelsize=8.8, width=0.9, length=3.0, colors=F4P["ink"])
    cbar.outline.set_linewidth(0.8)
    cbar.outline.set_edgecolor("#94A3B8")
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    panel_head(ax_c, "C", "Epitope plasticity vs. apo 3UP1 A")

    # ------------------------------------------------------------------
    # Panel D — Candidate compatibility across states
    # ------------------------------------------------------------------
    show = metrics[metrics["panel_d"] == 1].copy()
    d_order = ["3UP1_A", "3UP1_B", "3DI2_B", "3DI3_B", "5J11_B", "7OPB_A", "6P50_C", "6P67_G"]
    show["conformer"] = pd.Categorical(show["conformer"], categories=d_order, ordered=True)
    show = show.sort_values("conformer").reset_index(drop=True)
    despine(ax_d, grid=True)
    ax_d.xaxis.grid(False)

    x = np.arange(len(show))
    width = 0.185
    series = [
        ("mean_epi_contact_frac", "#0F4D92", "Epitope contacts"),
        ("mean_hotspot_frac", "#D9822B", "Hotspot triad"),
        ("frac_nag_clear", "#009E73", "Glycan ≥ 4 Å"),
        ("frac_clash_free", "#64748B", "Rigid-body clash-free"),
    ]
    # Highlight column band for selected template 3DI3 B
    tpl_idx = int(show.index[show["conformer"] == "3DI3_B"][0])
    ax_d.axvspan(tpl_idx - 0.44, tpl_idx + 0.44, color="#EFF6FF", zorder=0)

    for i, (col, color, _lab) in enumerate(series):
        vals = show[col].to_numpy(dtype=float)
        bars = ax_d.bar(
            x + (i - 1.5) * width, vals, width=width, color=color,
            edgecolor="white", linewidth=0.45, zorder=3,
        )
        if col == "frac_nag_clear":
            for bar, src in zip(bars, show["nag_source"]):
                if src == "transplanted":
                    bar.set_hatch("///")
                    bar.set_edgecolor("#065F46")
                    bar.set_linewidth(0.55)

    ax_d.set_xticks(x)
    xt = []
    for row in show.itertuples():
        tag = {
            "apo": "apo",
            "il7_holo": "IL-7",
            "tslp": "TSLP",
            "antagonist": "binder",
            "mab": "mAb",
        }[row.klass]
        sub = "D1" if row.conformer == "6P50_C" else tag
        prefix = "3DI3 B *" if row.conformer == "3DI3_B" else f"{row.pdb_id} {row.il7ra_chain}"
        xt.append(f"{prefix}\n({sub})")
    ax_d.set_xticklabels(xt, fontsize=8.4)
    for idx_lbl, row in enumerate(show.itertuples()):
        if row.conformer == "3DI3_B":
            ax_d.get_xticklabels()[idx_lbl].set_color("#0F4D92")
            ax_d.get_xticklabels()[idx_lbl].set_fontweight("bold")

    ax_d.set_ylim(0.0, 1.18)
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d.set_ylabel("Fraction of selected 20-design panel")
    ax_d.axhline(1.0, color="#94A3B8", lw=0.85, ls=(0, (3.0, 2.0)), zorder=1)

    handles = [Patch(facecolor=color, edgecolor="white", label=lab) for _c, color, lab in series]
    handles.append(Patch(facecolor="#009E73", edgecolor="#065F46", hatch="///", label="Mapped 3DI3 glycan"))
    ax_d.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.03),
        frameon=False, ncol=3, fontsize=8.2, handlelength=1.15,
        labelspacing=0.22, columnspacing=0.75, handletextpad=0.35, borderaxespad=0.0,
    )
    panel_head(ax_d, "D", "Candidate compatibility across states")

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{STEM}.png"
    pdf = OUT / f"{STEM}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return png, pdf


def assert_figure(png: Path, pdf: Path) -> None:
    raw = pdf.read_bytes()
    text = raw.decode("latin1", errors="ignore")
    if CJK.search(text):
        raise RuntimeError("CJK characters found in the PDF")
    if FORBIDDEN.search(text):
        raise RuntimeError(f"forbidden token in PDF: {FORBIDDEN.search(text).group(0)}")
    if png.stat().st_size < 50_000 or pdf.stat().st_size < 20_000:
        raise RuntimeError("figure file is unexpectedly small")
    blob = png.read_bytes()
    width, height = struct.unpack(">II", blob[16:24])
    expect = (int(round(FIG_W * 300)), int(round(FIG_H * 300)))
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
