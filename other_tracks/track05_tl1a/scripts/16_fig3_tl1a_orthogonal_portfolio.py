#!/usr/bin/env python3
"""Figure 3 for Track 5 (TL1A): Orthogonal consensus, 5-seed robustness, 20-seat diversity & 5 ns MD.

Follows the shared F4P / Nature house style (f4p_style.py):
- Compact 12.4 x 8.4 in canvas for crisp legibility at 880 px GitHub README width
- Unified T01–T20 portfolio identifiers across all panels
- Masked gray NaN cells ('n.d.') in Panel A and masked self-diagonal in Panel C
- Faint raw + bold smoothed MD RMSD traces in Panel D matching Main Figure 1C.
"""

from __future__ import annotations

import csv
import os
import struct
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
STYLE_DIR = ROOT / "runs" / "portfolio_nov30" / "scripts"
sys.path.insert(0, str(STYLE_DIR))
import f4p_style  # noqa: E402
from f4p_style import F4P  # noqa: E402

DRILL_CSV = TRACK / "runs" / "05_portfolio_drill" / "portfolio_20_drill.csv"
S5_CSV = TRACK / "runs" / "04_r1_evolution" / "esmfold2_5seed" / "esmfold2_5seed_summary.csv"
MD_DIR = TRACK / "runs" / "06_openmm_md"
FIG_DIR = TRACK / "figures"


def despine(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.tick_params(direction="out", length=3.4, width=1.0, colors=F4P["ink"], labelsize=9.2)
    ax.set_axisbelow(True)
    ax.grid(grid, color="#E2E8F0", alpha=0.65, linewidth=0.65, zorder=0)


def panel_head(ax, letter: str, title: str, x_let: float = -0.10, x_tit: float = -0.02, y: float = 1.055) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.2, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=12.0, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False,
    )


def pw_ident(s1: str, s2: str) -> float:
    """Global pairwise alignment identity matching Bio.Align(2, -1, -5, -0.5)."""
    try:
        from Bio import Align
        al = Align.PairwiseAligner()
        al.mode = "global"
        al.match_score = 2.0
        al.mismatch_score = -1.0
        al.open_gap_score = -5.0
        al.extend_gap_score = -0.5
        aln = al.align(s1, s2)[0]
        m = sum(sum(1 for i in range(a1 - a0) if s1[a0 + i] == s2[b0 + i]) for (a0, a1), (b0, b1) in zip(*aln.aligned))
        return 100.0 * m / max(1, min(len(s1), len(s2)))
    except ImportError:
        # Exact affine-gap Needleman-Wunsch fallback
        n, m_len = len(s1), len(s2)
        neg_inf = -1e9
        M = np.full((n + 1, m_len + 1), neg_inf)
        X = np.full((n + 1, m_len + 1), neg_inf)
        Y = np.full((n + 1, m_len + 1), neg_inf)
        M[0, 0] = 0.0
        for i in range(1, n + 1):
            X[i, 0] = -5.0 - 0.5 * (i - 1)
        for j in range(1, m_len + 1):
            Y[0, j] = -5.0 - 0.5 * (j - 1)
        for i in range(1, n + 1):
            ci = s1[i - 1]
            for j in range(1, m_len + 1):
                sc = 2.0 if ci == s2[j - 1] else -1.0
                M[i, j] = max(M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1]) + sc
                X[i, j] = max(M[i - 1, j] - 5.0, X[i - 1, j] - 0.5)
                Y[i, j] = max(M[i, j - 1] - 5.0, Y[i, j - 1] - 0.5)
        # Traceback exact matches
        i, j = n, m_len
        state = int(np.argmax([M[i, j], X[i, j], Y[i, j]]))
        matches = 0
        while i > 0 or j > 0:
            if state == 0:
                if s1[i - 1] == s2[j - 1]:
                    matches += 1
                sc = 2.0 if s1[i - 1] == s2[j - 1] else -1.0
                prev = M[i, j] - sc
                if abs(prev - M[i - 1, j - 1]) < 1e-6:
                    state = 0
                elif abs(prev - X[i - 1, j - 1]) < 1e-6:
                    state = 1
                else:
                    state = 2
                i -= 1
                j -= 1
            elif state == 1:
                state = 0 if abs(X[i, j] - (M[i - 1, j] - 5.0)) < 1e-6 else 1
                i -= 1
            else:
                state = 0 if abs(Y[i, j] - (M[i, j - 1] - 5.0)) < 1e-6 else 2
                j -= 1
        return 100.0 * matches / max(1, min(n, m_len))


def fnum(v) -> float:
    try:
        if v is None or str(v).strip() == "":
            return np.nan
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def short_tag(did: str) -> str:
    s = (
        did.replace("tl1a_tri_px1_", "")
        .replace("tl1a_tri_px2_", "")
        .replace("tl1a_tri_px3_", "")
        .replace("tl1a_tri_px4_", "")
        .replace("tl1a_px_", "")
        .replace("tl1a_", "")
    )
    s = (
        s.replace("boltz2_", "btz_")
        .replace("rfd3_176122_config_protein_binder_1_model_0_seq2", "rfd3_binder1_s2")
        .replace("_rank", "_r")
        .replace("__r1_", "_e")
        .replace("_b001_r0_mpnn7", "_m7")
        .replace("_b001_r0", "")
    )
    return s[:18]


def _read_pdb_ca_and_coords(pdb_path: Path):
    t_ca, b_ca, coords = [], [], []
    idx = 0
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            ch = line[21]
            name = line[12:16].strip()
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            coords.append(xyz)
            if name == "CA":
                if ch in ("A", "B", "C"):
                    t_ca.append(idx)
                elif ch == "D":
                    b_ca.append(idx)
            idx += 1
    return t_ca, b_ca, np.asarray(coords, dtype=np.float64)


def rolling_mean(vals: np.ndarray, window: int = 7) -> np.ndarray:
    pad = window // 2
    padded = np.pad(vals, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    port = list(csv.DictReader(DRILL_CSV.open()))
    s5_map = {r["design_id"]: r for r in csv.DictReader(S5_CSV.open())} if S5_CSV.is_file() else {}
    seat_id = {r["design_id"]: f"T{i + 1:02d}" for i, r in enumerate(port)}

    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(12.4, 8.5), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.16, 1.0], height_ratios=[1.06, 0.98],
        left=0.145, right=0.972, top=0.925, bottom=0.075,
        wspace=0.34, hspace=0.38,
    )

    # Panel A: 4-Oracle + Solubility Heatmap across 20-Seat Portfolio
    ax_a = fig.add_subplot(gs[0, 0])
    cols = ["ESM\n5-seed", "Boltz-2\nipSAE", "Chai-1\nMSA", "AF2-IG\nipTM", "Pred.\nsolub."]
    mat = np.zeros((len(port), len(cols)), dtype=float)
    for i, r in enumerate(port):
        mat[i, 0] = fnum(r.get("esm_5seed_mean") or r.get("trimer_ipsae_max"))
        mat[i, 1] = fnum(r.get("boltz2_ipsae"))
        mat[i, 2] = fnum(r.get("chai1_ipsae"))
        mat[i, 3] = fnum(r.get("af2ig_iptm"))
        mat[i, 4] = fnum(r.get("netsolp_sol"))

    cmap_a = LinearSegmentedColormap.from_list(
        "f4p_port_mat",
        [(0.00, "#F8FAFC"), (0.35, "#D6E6F4"), (0.65, "#4A89C8"), (1.00, "#0F4D92")],
    )
    cmap_a.set_bad("#EEF2F6")
    masked_a = np.ma.masked_invalid(mat)
    ax_a.imshow(masked_a, aspect="auto", cmap=cmap_a, vmin=0.30, vmax=0.98, interpolation="nearest")

    ax_a.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(port), 1), minor=True)
    ax_a.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax_a.grid(which="major", visible=False)
    ax_a.tick_params(which="minor", bottom=False, left=False)

    for i in range(len(port)):
        for j in range(len(cols)):
            v = mat[i, j]
            if np.isnan(v):
                ax_a.text(j, i, "n.d.", ha="center", va="center", fontsize=7.8, color="#64748B")
            else:
                wt = "bold" if v >= 0.80 or i in (0, 1) else "normal"
                col_t = "white" if v >= 0.63 else F4P["ink"]
                ax_a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.1, fontweight=wt, color=col_t)

    ax_a.set_xticks(range(len(cols)))
    ax_a.set_xticklabels(cols, fontsize=8.8, fontweight="bold")
    ax_a.set_yticks(range(len(port)))
    ax_a.set_yticklabels(
        [f"{seat_id[r['design_id']]} · {short_tag(r['design_id'])}" for r in port],
        fontsize=8.2,
    )
    for hero_idx in (0, 1, 10):
        ax_a.get_yticklabels()[hero_idx].set_fontweight("bold")
        ax_a.get_yticklabels()[hero_idx].set_color("#0F4D92")
    ax_a.tick_params(axis="both", length=0, pad=4)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    panel_head(ax_a, "A", "20-seat multi-predictor & solubility matrix", x_let=-0.34, x_tit=-0.25, y=1.055)

    # Panel B: 5-Seed ESMFold2 Reproducibility
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, grid=True)
    top14 = [r for r in port if r["design_id"] in s5_map and int(s5_map[r["design_id"]]["n_seeds"]) >= 3][:14]
    y_pos = np.arange(len(top14))
    for i, r in enumerate(top14):
        sr = s5_map[r["design_id"]]
        pts = [fnum(sr.get(f"esm_s{k}")) for k in range(5)]
        pts = [x for x in pts if not np.isnan(x)]
        mu, sd = float(sr["esm_5seed_mean"]), float(sr["esm_5seed_sd"])
        ax_b.errorbar(
            mu, i, xerr=sd, fmt="o", color="#0F4D92", ecolor="#64748B",
            elinewidth=1.3, capsize=2.8, markersize=5.6, zorder=4,
        )
        ax_b.scatter(pts, [i] * len(pts), s=20, color="#38BDF8", alpha=0.85, edgecolors="white", linewidths=0.4, zorder=5)
    ax_b.axvline(0.50, ls=(0, (3.2, 1.8)), color="#B64342", lw=1.05, label="0.50 gate")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"{seat_id[r['design_id']]} · {short_tag(r['design_id'])}" for r in top14], fontsize=8.3)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.28, 0.88)
    ax_b.set_xlabel("Full-trimer ESMFold2 ipSAE (5 seeds)", fontsize=10.5)
    ax_b.legend(frameon=False, loc="lower right", fontsize=8.8)
    panel_head(ax_b, "B", "5-seed ESMFold2 reproducibility", x_let=-0.32, x_tit=-0.22, y=1.055)

    # Panel C: Intra-20 Pairwise Sequence Identity Matrix (diagonal masked!)
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.05)
    ax_c = fig.add_subplot(gs_c[0, 0])
    cax_c = fig.add_subplot(gs_c[0, 1])
    pmat = np.full((len(port), len(port)), np.nan, dtype=float)
    max_off = 0.0
    for i in range(len(port)):
        for j in range(i + 1, len(port)):
            val = pw_ident(port[i]["sequence"], port[j]["sequence"])
            pmat[i, j] = pmat[j, i] = val
            max_off = max(max_off, val)

    cmap_c = LinearSegmentedColormap.from_list("f4p_seqid", ["#F8FAFC", "#BFDBFE", "#2563EB", "#0F4D92"])
    cmap_c.set_bad("#E2E8F0")
    im_c = ax_c.imshow(np.ma.masked_invalid(pmat), cmap=cmap_c, vmin=12.0, vmax=50.0, interpolation="nearest")
    ticks_c = list(range(0, len(port), 3))
    ax_c.set_xticks(ticks_c)
    ax_c.set_xticklabels([f"T{i + 1:02d}" for i in ticks_c], fontsize=8.5)
    ax_c.set_yticks(ticks_c)
    ax_c.set_yticklabels([f"T{i + 1:02d}" for i in ticks_c], fontsize=8.5)
    ax_c.set_xlabel("Portfolio seat", fontsize=10.5)
    ax_c.set_ylabel("Portfolio seat", fontsize=10.5)
    panel_head(ax_c, "C", f"Pairwise diversity (max off-diag {max_off:.1f}% < 50%)", x_let=-0.18, x_tit=-0.09, y=1.055)

    cb_c = fig.colorbar(im_c, cax=cax_c)
    cax_c.grid(False)
    cb_c.outline.set_linewidth(0.8)
    cb_c.outline.set_edgecolor("#94A3B8")
    cb_c.ax.tick_params(labelsize=8.5, length=2.8, width=0.9, colors=F4P["ink"])
    cb_c.set_label("Sequence identity (%)", fontsize=9.8)

    # Panel D: 5 ns Explicit-Solvent OpenMM Trimer MD Trajectories
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d, grid=True)
    md_sum = list(csv.DictReader((MD_DIR / "md_summary.csv").open()))
    cols_md = ["#0F4D92", "#009E73", "#D97706", "#7E579A"]

    def _read_rec(fh):
        hdr = fh.read(4)
        if not hdr or len(hdr) < 4:
            return None
        n = struct.unpack("<i", hdr)[0]
        buf = fh.read(n)
        tail = struct.unpack("<i", fh.read(4))[0]
        assert tail == n
        return buf

    def _load_dcd_frames(dcd_path: Path, n_atoms: int) -> np.ndarray:
        frames = []
        with dcd_path.open("rb") as fh:
            _read_rec(fh)
            _read_rec(fh)
            nat_buf = _read_rec(fh)
            assert struct.unpack("<i", nat_buf)[0] == n_atoms
            while True:
                b0 = _read_rec(fh)
                if b0 is None:
                    break
                bx = _read_rec(fh) if len(b0) == 48 else b0
                by = _read_rec(fh)
                bz = _read_rec(fh)
                if bx is None or by is None or bz is None:
                    break
                x = np.frombuffer(bx, dtype="<f4")
                y = np.frombuffer(by, dtype="<f4")
                z = np.frombuffer(bz, dtype="<f4")
                frames.append(np.stack([x, y, z], axis=1))
        return np.asarray(frames, dtype=np.float64)

    ax_d.axhspan(0.0, 4.0, color="#F0FDF4", alpha=0.55, zorder=0)
    ax_d.axhline(4.0, ls=(0, (3.2, 1.8)), color="#009E73", lw=1.0)
    ax_d.text(0.15, 4.08, "≤ 4.0 Å complex retention", fontsize=8.5, fontweight="bold", color="#047857", ha="left", va="bottom")

    for idx, mr in enumerate(md_sum):
        did = mr["design_id"]
        dcd = MD_DIR / did / f"{did}_prod.dcd"
        top = MD_DIR / did / f"{did}_dry.pdb"
        t_ca, b_ca, ref_xyz = _read_pdb_ca_and_coords(top)
        traj_xyz = _load_dcd_frames(dcd, len(ref_xyz))
        Q = ref_xyz[t_ca]
        q_c = Q.mean(axis=0)
        Q0 = Q - q_c
        rmsd_A = np.empty(len(traj_xyz), dtype=np.float64)
        for fi in range(len(traj_xyz)):
            P = traj_xyz[fi, t_ca]
            p_c = P.mean(axis=0)
            P0 = P - p_c
            H = P0.T @ Q0
            U, _, Vt = np.linalg.svd(H)
            d = np.linalg.det(Vt.T @ U.T)
            R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0]) @ U.T
            b_aln = (traj_xyz[fi, b_ca] - p_c) @ R.T + q_c
            diff = b_aln - ref_xyz[b_ca]
            rmsd_A[fi] = np.sqrt(np.mean(np.sum(diff * diff, axis=-1)))
        assert abs(float(np.mean(rmsd_A)) - float(mr["md_binder_rmsd_mean_A"])) < 0.05
        t_ns = np.linspace(0.0, float(mr["prod_ns"]), len(rmsd_A))
        sid = seat_id.get(did, short_tag(did))
        hot_pct = float(mr["md_hot14_persistence"]) * 100.0 if float(mr["md_hot14_persistence"]) <= 1.0 else float(mr["md_hot14_persistence"])
        col_m = cols_md[idx % len(cols_md)]
        ax_d.plot(t_ns, rmsd_A, lw=0.65, alpha=0.18, color=col_m, zorder=2)
        ax_d.plot(
            t_ns, rolling_mean(rmsd_A, 7), lw=2.0, color=col_m, zorder=4,
            label=f"{sid} · {float(mr['md_binder_rmsd_mean_A']):.2f} Å ({hot_pct:.0f}% hot)",
        )
    ax_d.set_xlabel("Simulation time (ns)", fontsize=10.5)
    ax_d.set_ylabel("Trimer-aligned binder Cα RMSD (Å)", fontsize=10.5)
    ax_d.set_xlim(0.0, 5.0)
    ax_d.set_ylim(0.0, 4.65)
    ax_d.legend(frameon=False, loc="lower right", ncol=2, fontsize=8.3, columnspacing=0.8, handlelength=1.4)
    panel_head(ax_d, "D", "5 ns explicit-solvent trimer MD", x_let=-0.16, x_tit=-0.06, y=1.055)

    out_png = FIG_DIR / "fig3_tl1a_orthogonal_portfolio.png"
    out_pdf = FIG_DIR / "fig3_tl1a_orthogonal_portfolio.pdf"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[fig3] wrote {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
