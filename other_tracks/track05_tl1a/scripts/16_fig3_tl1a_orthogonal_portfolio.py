#!/root/miniconda3/bin/python
"""Figure 3 for Track 5 (TL1A): Orthogonal consensus, 5-seed robustness, 20-seat diversity & 5 ns MD.

Pure English labels, zero footer, 300 dpi PNG + PDF under track05_tl1a/figures/.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import struct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from Bio import Align
from Bio.PDB import PDBParser

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
STYLE_DIR = ROOT / "runs" / "portfolio_nov30" / "scripts"
sys.path.insert(0, str(STYLE_DIR))
import f4p_style  # noqa: E402

DRILL_CSV = TRACK / "runs" / "05_portfolio_drill" / "portfolio_20_drill.csv"
S5_CSV = TRACK / "runs" / "04_r1_evolution" / "esmfold2_5seed" / "esmfold2_5seed_summary.csv"
MD_DIR = TRACK / "runs" / "06_openmm_md"
FIG_DIR = TRACK / "figures"


def pw_ident(al, s1: str, s2: str) -> float:
    aln = al.align(s1, s2)[0]
    m = sum(sum(1 for i in range(a1 - a0) if s1[a0 + i] == s2[b0 + i]) for (a0, a1), (b0, b1) in zip(*aln.aligned))
    return 100.0 * m / max(1, min(len(s1), len(s2)))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def short_label(did: str) -> str:
    s = did.replace("tl1a_tri_px1_", "").replace("tl1a_tri_px2_", "").replace("tl1a_tri_px3_", "").replace("tl1a_tri_px4_", "").replace("tl1a_px_", "").replace("tl1a_", "")
    s = s.replace("boltz2_", "btz_").replace("config_protein_binder_", "cb").replace("_model_0_seq", "s").replace("_mpnn7", "m7")
    return s[:26]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    port = list(csv.DictReader(DRILL_CSV.open()))
    s5_map = {r["design_id"]: r for r in csv.DictReader(S5_CSV.open())} if S5_CSV.is_file() else {}

    f4p_style.apply_f4p_style()
    fig = plt.figure(figsize=(16.5, 11.0), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0], wspace=0.30, hspace=0.35)

    # Panel A: 4-Oracle + Solubility Heatmap across 20-Seat Portfolio
    ax_a = fig.add_subplot(gs[0, 0])
    cols = ["ESM 5-Seed", "Boltz-2", "Chai-1 MSA", "AF2-IG ipTM", "Solubility"]
    mat = np.zeros((len(port), len(cols)), dtype=float)
    for i, r in enumerate(port):
        mat[i, 0] = fnum(r.get("esm_5seed_mean") or r.get("trimer_ipsae_max"))
        mat[i, 1] = fnum(r.get("boltz2_ipsae"))
        mat[i, 2] = fnum(r.get("chai1_ipsae"))
        mat[i, 3] = fnum(r.get("af2ig_iptm"))
        mat[i, 4] = fnum(r.get("netsolp_sol"))
    im_a = ax_a.imshow(np.nan_to_num(mat, nan=0.0), aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    for i in range(len(port)):
        for j in range(len(cols)):
            v = mat[i, j]
            txt = "NA" if np.isnan(v) else f"{v:.2f}"
            ax_a.text(j, i, txt, ha="center", va="center", fontsize=8.0, color="white" if (not np.isnan(v) and v >= 0.62) else "#1E293B")
    ax_a.set_xticks(range(len(cols)))
    ax_a.set_xticklabels(cols, fontsize=9.5, fontweight="bold")
    ax_a.set_yticks(range(len(port)))
    ax_a.set_yticklabels([f"#{i+1:02d} {short_label(r['design_id'])}" for i, r in enumerate(port)], fontsize=8.2)
    ax_a.set_title("A   20-Seat Portfolio Multi-Oracle & Solubility Matrix", loc="left", fontsize=13.0, fontweight="bold", pad=8)

    # Panel B: 5-Seed ESMFold2 Stability (Mean +/- SD + Individual Seeds)
    ax_b = fig.add_subplot(gs[0, 1])
    top14 = [r for r in port if r["design_id"] in s5_map and int(s5_map[r["design_id"]]["n_seeds"]) >= 3][:14]
    y_pos = np.arange(len(top14))
    for i, r in enumerate(top14):
        sr = s5_map[r["design_id"]]
        pts = [fnum(sr.get(f"esm_s{k}")) for k in range(5)]
        pts = [x for x in pts if not np.isnan(x)]
        mu, sd = float(sr["esm_5seed_mean"]), float(sr["esm_5seed_sd"])
        ax_b.errorbar(mu, i, xerr=sd, fmt="o", color="#0F4D92", ecolor="#64748B", elinewidth=1.4, capsize=3, markersize=6, zorder=4)
        ax_b.scatter(pts, [i] * len(pts), s=22, color="#4DBBD5", alpha=0.85, edgecolors="white", linewidths=0.4, zorder=5)
    ax_b.axvline(0.50, ls="--", color="#B64342", lw=1.1, label="Threshold 0.50")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([short_label(r["design_id"]) for r in top14], fontsize=8.5)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.25, 0.90)
    ax_b.set_xlabel("Official Full-Trimer ESMFold2 ipSAE (Seeds 0-4)")
    ax_b.legend(frameon=False, loc="lower right", fontsize=9.0)
    ax_b.set_title("B   5-Seed ESMFold2 Reproducibility", loc="left", fontsize=13.0, fontweight="bold", pad=8)

    # Panel C: Intra-20 Pairwise Sequence Identity Matrix (<50% Enforced)
    ax_c = fig.add_subplot(gs[1, 0])
    al = Align.PairwiseAligner()
    al.mode = "global"; al.match_score = 2.0; al.mismatch_score = -1.0; al.open_gap_score = -5.0; al.extend_gap_score = -0.5
    pmat = np.eye(len(port)) * 100.0
    max_off = 0.0
    for i in range(len(port)):
        for j in range(i + 1, len(port)):
            val = pw_ident(al, port[i]["sequence"], port[j]["sequence"])
            pmat[i, j] = pmat[j, i] = val
            max_off = max(max_off, val)
    im_c = ax_c.imshow(pmat, cmap="PuBu", vmin=0, vmax=60)
    cb_c = fig.colorbar(im_c, ax=ax_c, pad=0.02, shrink=0.88)
    cb_c.set_label("Pairwise Identity (%)", fontsize=9.5)
    ax_c.set_xticks(range(0, len(port), 2))
    ax_c.set_xticklabels([f"{i+1}" for i in range(0, len(port), 2)], fontsize=8.5)
    ax_c.set_yticks(range(0, len(port), 2))
    ax_c.set_yticklabels([f"{i+1}" for i in range(0, len(port), 2)], fontsize=8.5)
    ax_c.set_xlabel("Seat Index")
    ax_c.set_ylabel("Seat Index")
    ax_c.set_title(f"C   Intra-20 Pairwise Diversity (Max Off-Diag = {max_off:.1f}% < 50%)", loc="left", fontsize=13.0, fontweight="bold", pad=8)

    # Panel D: 5 ns Explicit-Solvent OpenMM Trimer MD Trajectories
    ax_d = fig.add_subplot(gs[1, 1])
    md_sum = list(csv.DictReader((MD_DIR / "md_summary.csv").open()))
    cols_md = ["#0F4D92", "#2E8B57", "#E69F00", "#882255"]
    pdb_parser = PDBParser(QUIET=True)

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
            _read_rec(fh)  # CORD header
            _read_rec(fh)  # title
            nat_buf = _read_rec(fh)
            assert struct.unpack("<i", nat_buf)[0] == n_atoms
            while True:
                b0 = _read_rec(fh)
                if b0 is None:
                    break
                if len(b0) == 48:  # 6 doubles unit-cell block
                    bx = _read_rec(fh)
                else:
                    bx = b0
                by = _read_rec(fh)
                bz = _read_rec(fh)
                if bx is None or by is None or bz is None:
                    break
                x = np.frombuffer(bx, dtype="<f4")
                y = np.frombuffer(by, dtype="<f4")
                z = np.frombuffer(bz, dtype="<f4")
                frames.append(np.stack([x, y, z], axis=1))
        return np.asarray(frames, dtype=np.float64)  # in Angstroms

    for idx, mr in enumerate(md_sum):
        did = mr["design_id"]
        dcd = MD_DIR / did / f"{did}_prod.dcd"
        top = MD_DIR / did / f"{did}_dry.pdb"
        st = pdb_parser.get_structure("ref", str(top))[0]
        all_atoms = [a for ch in st for res in ch for a in res]
        t_ca = [i for i, a in enumerate(all_atoms) if a.get_parent().get_parent().id in ("A", "B", "C") and a.get_name() == "CA"]
        b_ca = [i for i, a in enumerate(all_atoms) if a.get_parent().get_parent().id == "D" and a.get_name() == "CA"]
        ref_xyz = np.array([a.get_coord() for a in all_atoms], dtype=np.float64)
        traj_xyz = _load_dcd_frames(dcd, len(all_atoms))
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
        assert abs(float(np.mean(rmsd_A)) - float(mr["md_binder_rmsd_mean_A"])) < 0.05, (did, np.mean(rmsd_A), mr["md_binder_rmsd_mean_A"])
        t_ns = np.linspace(0.0, float(mr["prod_ns"]), len(rmsd_A))
        lbl = f"{short_label(did)} (mean {mr['md_binder_rmsd_mean_A']} \u00c5, hot {mr['md_hot14_persistence']})"
        ax_d.plot(t_ns, rmsd_A, lw=1.7, color=cols_md[idx % len(cols_md)], label=lbl)
    ax_d.axhline(4.0, ls="--", color="#94A3B8", lw=1.0)
    ax_d.set_xlabel("Production Simulation Time (ns)")
    ax_d.set_ylabel("Trimer-Aligned Binder CA RMSD (\u00c5)")
    ax_d.set_ylim(0.0, 4.5)
    ax_d.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax_d.set_title("D   5 ns Explicit-Solvent OpenMM Trimer Complex MD", loc="left", fontsize=13.0, fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.14, right=0.96, top=0.93, bottom=0.07)
    out_png = FIG_DIR / "fig3_tl1a_orthogonal_portfolio.png"
    out_pdf = FIG_DIR / "fig3_tl1a_orthogonal_portfolio.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig3] wrote {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
