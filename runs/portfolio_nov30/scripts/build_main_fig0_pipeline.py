#!/usr/bin/env python3
"""Main Figure 1 (main_fig0_pipeline_architecture.{png,pdf}).

Focused 3-stage receptor-centered visual workflow + orthogonal & MD validation:
  - Panel A: 3 large, high-impact Studio-PyMOL stages on the unified IL-7Ra frame:
      (1) 0-Cys de novo generation: 6 diverse binder topologies superimposed in
          the glycan-flanked IL-7Ra D1-D2 cleft (3,513 candidates)
      (2) Core-locked shell redesign: two-zone complex highlighting the frozen
          < 8 A interface core (deep navy) vs. editable >= 8 A distal shell (gold spheres)
      (3) Orthogonal & MD selection: 2x2 bound complex quartet (C1, C42, C2, C26)
          representing the 20 low-homology leads (< 50% seq ID)
  - Panel B: Paired before/after orthogonal confidence dumbbell plot
  - Panel C: 10 ns explicit-solvent MD interquartile band (n = 20) + Lead C1 & C42
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, FancyBboxPatch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

ROOT = Path("/root/autodl-tmp/changjiang")
STAGE_ROOT = Path("/root/autodl-tmp/changjiang_github_stage")
PORT = ROOT / "runs" / "portfolio_nov30"
V2_ASSETS = PORT / "pymol_renders" / "v2_assets"

V4_CSV = ROOT / "runs" / "leaderboard_v4_readonly" / "master_joined_v4.csv"
TRIAGE_TSV = PORT / "outsider_triage.tsv"
FUNNEL_TSV = PORT / "funnel_report.tsv"
TRAJ_DIR = PORT / "p1_md_openmm"

OUT_DIR = ROOT / "docs" / "figures"
STAGE_OUT_DIR = STAGE_ROOT / "docs" / "figures"
PNG_PATH = OUT_DIR / "main_fig0_pipeline_architecture.png"
PDF_PATH = OUT_DIR / "main_fig0_pipeline_architecture.pdf"

DT_NS = 0.02

CJK_RE = re.compile(r"[\u3400-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{15,}")
FORBIDDEN_RE = re.compile(
    r"(5090|grok|astra|codex|cursor|venusg|netsolp|matwings|asterfire|subagent|\bgpu\b)",
    re.IGNORECASE,
)


def despine_clean(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(direction="out", length=3.5, width=1.05, colors=F4P["ink"], labelsize=9.8)
    ax.grid(False)
    ax.set_axisbelow(True)


def load_cropped_rgb(path: Path, pad: int = 8, thresh: int = 249) -> np.ndarray:
    with Image.open(path) as raw:
        rgb = np.asarray(raw.convert("RGB"))
    mask = np.any(rgb < thresh, axis=2)
    ys, xs = np.where(mask)
    if len(xs) and len(ys):
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(rgb.shape[1], int(xs.max()) + pad + 1)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(rgb.shape[0], int(ys.max()) + pad + 1)
        rgb = rgb[y0:y1, x0:x1]
    return rgb


def fit_on_canvas(arr: np.ndarray, cw: int = 1120, ch: int = 840, margin: int = 18) -> np.ndarray:
    im = Image.fromarray(arr)
    w, h = im.size
    scale = min((cw - 2 * margin) / max(w, 1), (ch - 2 * margin) / max(h, 1))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    canvas.paste(resized, ((cw - nw) // 2, (ch - nh) // 2))
    return np.asarray(canvas)


def build_stage3_quartet() -> np.ndarray:
    """2x2 bound complex gallery of 4 distinct selected topologies (C1, C42, C2, C26)."""
    names = ["cpx_C1.png", "cpx_C42.png", "cpx_C2.png", "cpx_C26.png"]
    cw, ch = 1120, 840
    cell_w, cell_h = 530, 404
    gap_x, gap_y = 24, 16
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    x0_base = (cw - (2 * cell_w + gap_x)) // 2
    y0_base = (ch - (2 * cell_h + gap_y)) // 2
    for idx, fn in enumerate(names):
        r, c = divmod(idx, 2)
        arr = load_cropped_rgb(V2_ASSETS / fn, pad=4)
        im = Image.fromarray(arr)
        w, h = im.size
        sc = min((cell_w - 20) / max(w, 1), (cell_h - 46) / max(h, 1))
        nw, nh = int(round(w * sc)), int(round(h * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        cx = x0_base + c * (cell_w + gap_x) + (cell_w - nw) // 2
        cy = y0_base + r * (cell_h + gap_y) + 6 + (cell_h - 44 - nh) // 2
        canvas.paste(res, (cx, cy))
    return np.asarray(canvas)


def plot_panel_a(fig, slot) -> None:
    """3-stage receptor-centered visual workflow with rich Studio-PyMOL scenes."""
    sub = slot.subgridspec(
        1, 5,
        width_ratios=[1.12, 0.21, 1.14, 0.21, 1.14],
        wspace=0.01,
    )

    stages = [
        (
            0,
            "1  0-Cys de novo generation",
            "D1–D2 cleft · ≥ 8 Å glycan-clear",
            fit_on_canvas(load_cropped_rgb(V2_ASSETS / "fig1_stage1_ensemble.png", pad=6), margin=8),
        ),
        (
            2,
            "2  Core-locked shell redesign",
            "Freeze < 8 Å core · Scrub surface",
            fit_on_canvas(load_cropped_rgb(V2_ASSETS / "fig1_stage2_shell.png", pad=6), margin=12),
        ),
        (
            4,
            "3  5-predictor & MD selection",
            "MILP diversity · < 50% seq ID",
            build_stage3_quartet(),
        ),
    ]

    first_ax = None
    for col, title, subtitle, img in stages:
        ax = fig.add_subplot(sub[0, col])
        if first_ax is None:
            first_ax = ax
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        # Subtle soft card frame behind each stage's 3D showcase
        card = FancyBboxPatch(
            (0.015, 0.02), 0.97, 0.78,
            boxstyle="round,pad=0.012,rounding_size=0.03",
            facecolor="white", edgecolor="#E2E8F0", linewidth=0.95, zorder=1,
        )
        ax.add_patch(card)

        ax.text(0.02, 0.935, title, fontsize=12.0, fontweight="bold", color=F4P["ink"], ha="left", va="center")
        ax.text(0.02, 0.848, subtitle, fontsize=9.5, color="#475569", ha="left", va="center")

        if col in (0, 2):
            img_ax = ax.inset_axes([0.04, 0.115, 0.92, 0.675], zorder=2)
        else:
            img_ax = ax.inset_axes([0.025, 0.03, 0.95, 0.76], zorder=2)
        img_ax.imshow(img, interpolation="lanczos")
        img_ax.axis("off")

        fx = [pe.withStroke(linewidth=2.8, foreground="white")]
        if col == 0:
            ax.text(0.055, 0.048, "N-glycans", fontsize=8.9, fontweight="bold", color="#7E579A", ha="left", va="bottom", zorder=4)
            ax.text(0.945, 0.048, "Diverse 0-Cys folds", fontsize=8.9, fontweight="bold", color="#0F4D92", ha="right", va="bottom", zorder=4)
        elif col == 2:
            ax.text(0.055, 0.048, "Core frozen (< 8 Å)", fontsize=8.9, fontweight="bold", color="#0F4D92", ha="left", va="bottom", zorder=4)
            ax.text(0.945, 0.048, "Edited shell (gold)", fontsize=8.9, fontweight="bold", color="#B45309", ha="right", va="bottom", zorder=4)
        elif col == 4:
            for (lx, ly, lab, col_l) in (
                (0.25, 0.515, "Lead C1", "#0F4D92"),
                (0.75, 0.515, "C42", "#009E73"),
                (0.25, 0.015, "C2", "#B45309"),
                (0.75, 0.015, "C26", "#7E579A"),
            ):
                tl = img_ax.text(lx, ly, lab, transform=img_ax.transAxes, fontsize=8.9, fontweight="bold", color=col_l, ha="center", va="bottom")
                tl.set_path_effects(fx)

    transitions = [
        (1, "3,513 → 84", "consensus"),
        (3, "84 → 20", "panel"),
    ]
    for col_idx, top_txt, bot_txt in transitions:
        ax_t = fig.add_subplot(sub[0, col_idx])
        ax_t.set_xlim(0.0, 1.0)
        ax_t.set_ylim(0.0, 1.0)
        ax_t.axis("off")
        arr = FancyArrowPatch(
            (0.06, 0.42),
            (0.94, 0.42),
            arrowstyle="-|>,head_length=0.38,head_width=0.22",
            mutation_scale=12.0,
            lw=1.7,
            color="#475569",
        )
        ax_t.add_patch(arr)
        ax_t.text(0.50, 0.49, top_txt, fontsize=9.8, fontweight="bold", color=F4P["ink"], ha="center", va="bottom")
        ax_t.text(0.50, 0.35, bot_txt, fontsize=8.8, color="#64748B", ha="center", va="top")

    f4p_style.add_panel_label(first_ax, "A", x=0.005, y=1.015, fontsize=16.5)


def load_refinement_pairs() -> list[dict]:
    v4 = pd.read_csv(V4_CSV)
    triage = pd.read_csv(TRIAGE_TSV, sep="\t")

    specs = [
        ("Lead C1", "boltz2_core_L96_b011_r0", "boltz2_core_L96_b011_r0__mpnn_surf_6"),
        ("C2", "boltz2_core_L80_b002_r0", "boltz2_core_L80_b002_r0__ng_14"),
        ("C44", "boltz2_core_L96_b007_r0", "boltz2_core_L96_b007_r0__mpnn_surf_2"),
        ("C47", "run_0_il7ra_core_L90_chunk2_sample_50_seq0_seq0_sample_0", "il7ra_core_L90_rank_5__mpnn_surf_8"),
        ("C16", "run_0_il7ra_b3_core_L68_chunk3_sample_33_seq0_seq0_sample_0", "t3c016__r2step_2"),
        ("C10", "il7ra_wide_L70_rank_16", "il7ra_wide_L70_rank_16__N41T"),
    ]

    rows = []
    for label, par_id, chd_id in specs:
        rp = v4[v4["design_id"] == par_id].iloc[0]
        p_orth = min(float(rp["v4_ptx_min"]), float(rp["v4_btz_min"]))
        p_chai = float(rp["v4_chai1_iptm_final"])

        rc_df = v4[v4["design_id"] == chd_id]
        if len(rc_df):
            rc = rc_df.iloc[0]
            c_orth = min(float(rc["v4_ptx_min"]), float(rc["v4_btz_min"]))
            c_chai = float(rc["v4_chai1_iptm_final"])
        else:
            rt = triage[triage["design_id"] == chd_id].iloc[0]
            c_orth = min(float(rt["ptx_min"]), float(rt["btz_min"]))
            c_chai = float(rt["chai1_iptm"])

        rows.append(
            {
                "label": label,
                "is_lead": label == "Lead C1",
                "p_orth": p_orth,
                "c_orth": c_orth,
                "p_chai": p_chai,
                "c_chai": c_chai,
            }
        )
    return rows


def plot_panel_b(fig, slot) -> None:
    """Minimalist pure-white paired dumbbell plot across orthogonal predictors."""
    rows = load_refinement_pairs()
    sub = slot.subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.14)
    ax_orth = fig.add_subplot(sub[0, 0])
    ax_chai = fig.add_subplot(sub[0, 1], sharey=ax_orth)

    n = len(rows)
    y_pos = np.arange(n)[::-1]

    ax_orth.axvline(0.75, color="#94A3B8", lw=1.05, ls=(0, (3.0, 1.8)), zorder=1)
    ax_orth.text(0.744, 0.03, "0.75", transform=ax_orth.get_xaxis_transform(), fontsize=9.2, color="#475569", ha="right", va="bottom")

    ax_chai.axvline(0.60, color="#94A3B8", lw=1.05, ls=(0, (3.0, 1.8)), zorder=1)
    ax_chai.text(0.593, 0.03, "0.60", transform=ax_chai.get_xaxis_transform(), fontsize=9.2, color="#475569", ha="right", va="bottom")

    for y, r in zip(y_pos, rows):
        col = F4P["blue_dark"] if r["is_lead"] else "#009E73"
        for ax_cur, p_val, c_val in ((ax_orth, r["p_orth"], r["c_orth"]), (ax_chai, r["p_chai"], r["c_chai"])):
            ax_cur.plot([p_val, c_val], [y, y], color="#94A3B8", lw=1.6, zorder=2)
            if abs(c_val - p_val) >= 0.016:
                arr = FancyArrowPatch(
                    (p_val, y),
                    (c_val, y),
                    arrowstyle="-|>,head_length=0.28,head_width=0.16",
                    mutation_scale=9.0,
                    lw=1.5,
                    color=col,
                    shrinkA=3.8,
                    shrinkB=4.2,
                    zorder=3,
                )
                ax_cur.add_patch(arr)
            ax_cur.scatter([p_val], [y], s=46, facecolor="white", edgecolor="#64748B", linewidth=1.25, zorder=4)
            ax_cur.scatter(
                [c_val],
                [y],
                s=115 if r["is_lead"] else 58,
                marker="*" if r["is_lead"] else "o",
                facecolor=col,
                edgecolor=F4P["ink"],
                linewidth=0.6,
                zorder=5,
            )

    ax_orth.set_yticks(y_pos)
    ax_orth.set_yticklabels([r["label"] for r in rows], fontsize=10.2, fontweight="bold", color=F4P["ink"])
    ax_orth.get_yticklabels()[0].set_color(F4P["blue_dark"])
    ax_orth.set_xlim(0.68, 0.88)
    ax_orth.set_ylim(-0.55, n - 0.30)
    ax_orth.set_xticks([0.70, 0.75, 0.80, 0.85])
    ax_orth.set_xlabel("min(Protenix, Boltz-2) ipSAE", fontsize=10.8)
    ax_orth.set_title("Surface redesign", loc="left", pad=12, fontsize=12.2, fontweight="bold", color=F4P["ink"])
    despine_clean(ax_orth)

    ax_chai.set_xlim(0.53, 0.86)
    ax_chai.set_xticks([0.6, 0.7, 0.8])
    ax_chai.set_xlabel("Chai-1 ipTM", fontsize=10.8)
    ax_chai.tick_params(labelleft=False)
    despine_clean(ax_chai)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#64748B", markeredgewidth=1.25, markersize=6.2, label="Before"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#009E73", markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=6.4, label="After"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=F4P["blue_dark"], markeredgecolor=F4P["ink"], markeredgewidth=0.6, markersize=9.4, label="Lead C1"),
    ]
    ax_chai.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.03),
        ncol=3,
        frameon=False,
        fontsize=9.4,
        handletextpad=0.28,
        columnspacing=0.65,
    )
    f4p_style.add_panel_label(ax_orth, "B", x=-0.34, y=1.08, fontsize=16.5)


def read_dcd_xyz(path: Path) -> np.ndarray:
    data = path.read_bytes()
    pos = 0

    def record() -> bytes:
        nonlocal pos
        (nbytes,) = struct.unpack_from("<i", data, pos)
        pos += 4
        blob = data[pos : pos + nbytes]
        pos += nbytes
        (end,) = struct.unpack_from("<i", data, pos)
        pos += 4
        if nbytes != end:
            raise RuntimeError(f"Broken DCD record in {path.name}")
        return blob

    header = record()
    nframes = struct.unpack("<21i", header)[1]
    record()
    natom = struct.unpack("<i", record()[:4])[0]
    xyz = np.empty((nframes, natom, 3), dtype=np.float64)
    for frame in range(nframes):
        record()
        xyz[frame, :, 0] = np.frombuffer(record(), dtype="<f4")
        xyz[frame, :, 1] = np.frombuffer(record(), dtype="<f4")
        xyz[frame, :, 2] = np.frombuffer(record(), dtype="<f4")
    return xyz


def ca_indices(pdb: Path, chain: str) -> np.ndarray:
    found = []
    idx = 0
    with pdb.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[12:16].strip() == "CA" and line[21] == chain:
                found.append(idx)
            idx += 1
    return np.asarray(found, dtype=int)


def binder_ca_rmsd(xyz: np.ndarray, binder: np.ndarray) -> np.ndarray:
    mobile = xyz[:, binder, :]
    target = mobile[0]
    centered = mobile - mobile.mean(axis=1)[:, None, :]
    target_c = target - target.mean(axis=0)
    cov = np.einsum("fni,nj->fij", centered, target_c)
    left, _, right = np.linalg.svd(cov)
    rot = left @ right
    flipped = np.linalg.det(rot) < 0
    if np.any(flipped):
        left = left.copy()
        left[flipped, :, -1] *= -1.0
        rot = left @ right
    aligned = np.einsum("fni,fij->fnj", centered, rot) + target.mean(axis=0)
    delta = aligned - target
    return np.sqrt((delta * delta).sum(axis=2).mean(axis=1))


def rolling_mean(vals: np.ndarray, window: int = 13) -> np.ndarray:
    pad = window // 2
    padded = np.pad(vals, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def plot_panel_c(fig, slot) -> None:
    """Minimalist 10 ns MD plot: 20-design portfolio IQR band & median + Lead C1 & C42."""
    ax = fig.add_subplot(slot)

    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    selected_ids = funnel.loc[funnel["decision"].astype(str).str.startswith("selected"), "design_id"].tolist()

    all_curves = []
    hero_curves = {}
    time_ns = None
    for did in selected_ids:
        folder = TRAJ_DIR / did
        xyz = read_dcd_xyz(folder / f"{did}_prod.dcd")
        bca = ca_indices(folder / f"{did}_dry.pdb", "B")
        rmsd = binder_ca_rmsd(xyz, bca)[1:]
        if time_ns is None:
            time_ns = (np.arange(1, rmsd.size + 1) + 1) * DT_NS
        sm = rolling_mean(rmsd, 13)
        all_curves.append(sm)
        if did == "boltz2_core_L96_b011_r0__mpnn_surf_6":
            hero_curves["C1"] = (sm, float(rmsd.mean()))
        elif did == "il7ra_wide_L92_rank_1":
            hero_curves["C42"] = (sm, float(rmsd.mean()))

    mat = np.vstack(all_curves)
    q25 = np.percentile(mat, 25, axis=0)
    q50 = np.percentile(mat, 50, axis=0)
    q75 = np.percentile(mat, 75, axis=0)

    ax.axhline(2.0, color="#94A3B8", lw=1.0, ls=(0, (3.0, 1.8)), zorder=1)
    ax.text(9.85, 2.05, "2.0 Å", fontsize=9.2, color="#475569", ha="right", va="bottom")

    ax.fill_between(time_ns, q25, q75, color="#DCE6F2", alpha=0.88, lw=0, zorder=2)
    ax.plot(time_ns, q50, color="#64748B", lw=1.2, ls=(0, (2.6, 1.6)), zorder=3)

    c42_sm, c42_mu = hero_curves["C42"]
    c1_sm, c1_mu = hero_curves["C1"]
    ax.plot(time_ns, c42_sm, color="#009E73", lw=2.0, solid_capstyle="round", zorder=4)
    ax.plot(time_ns, c1_sm, color=F4P["blue_dark"], lw=2.35, solid_capstyle="round", zorder=5)

    handles = [
        Line2D([0], [0], color=F4P["blue_dark"], lw=2.35, label=f"Lead C1 ({c1_mu:.2f} Å, 91% contacts)"),
        Line2D([0], [0], color="#009E73", lw=2.0, label=f"C42 ({c42_mu:.2f} Å, 87% contacts)"),
        Patch(facecolor="#DCE6F2", edgecolor="#64748B", linewidth=0.7, label="20-design panel (IQR)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=False,
        fontsize=9.3,
        handlelength=1.4,
        labelspacing=0.26,
        borderaxespad=0.0,
    )

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.40, 2.75)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel("Simulation time (ns)", fontsize=10.8)
    ax.set_ylabel("Binder fold Cα RMSD (Å)", fontsize=10.8)
    ax.set_title("10 ns explicit-solvent MD (n = 20)", loc="left", pad=12, fontsize=12.2, fontweight="bold", color=F4P["ink"])
    despine_clean(ax)
    f4p_style.add_panel_label(ax, "C", x=-0.14, y=1.08, fontsize=16.5)


def assert_clean(fig) -> None:
    texts = []
    for artist in fig.findobj(lambda obj: hasattr(obj, "get_text")):
        val = artist.get_text()
        if val:
            texts.append(val)
    blob = "\n".join(texts)
    if CJK_RE.search(blob):
        raise RuntimeError("CJK text inside figure")
    if PEPTIDE_RE.search(blob):
        raise RuntimeError("Amino-acid sequence inside figure")
    if FORBIDDEN_RE.search(blob):
        raise RuntimeError(f"Forbidden token inside figure: {FORBIDDEN_RE.search(blob).group(0)}")
    if "->" in blob or ">=" in blob or "<=" in blob:
        raise RuntimeError("Raw ASCII arrow/comparison inside figure; use Unicode")


def build() -> None:
    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(10.2, 6.55), dpi=300, facecolor="white")
    gs_top = fig.add_gridspec(1, 1, left=0.015, right=0.985, top=0.945, bottom=0.490)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.00], left=0.092, right=0.982, top=0.390, bottom=0.090, wspace=0.25)

    plot_panel_a(fig, gs_top[0])
    plot_panel_b(fig, gs_bot[0])
    plot_panel_c(fig, gs_bot[1])

    assert_clean(fig)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PDF_PATH, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    if STAGE_OUT_DIR.exists():
        shutil.copy2(PNG_PATH, STAGE_OUT_DIR / PNG_PATH.name)
        shutil.copy2(PDF_PATH, STAGE_OUT_DIR / PDF_PATH.name)

    with Image.open(PNG_PATH) as im:
        print(f"WROTE {PNG_PATH} ({im.size[0]}x{im.size[1]}, {PNG_PATH.stat().st_size} bytes)")
    print(f"WROTE {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
