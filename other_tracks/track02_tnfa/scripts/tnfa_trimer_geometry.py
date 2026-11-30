#!/usr/bin/env python3
"""C3-invariant geometry, receptor cleft hotspot, and VHH compliance metrics for TNF-alpha trimer."""

from __future__ import annotations

import itertools
from pathlib import Path

import gemmi
import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
WT_PDB = TRACK / "data" / "pdbs" / "tnfa_1tnf_trimer_clean.pdb"
CHAIN_LEN = 157  # Val77-Leu233 of P01375

# TNFR1 (8ZUI) + TNFR2 (3ALQ) inter-protomer receptor-blocking cleft hotspots (1-indexed 1..157)
TNFR_PATCH_A = (20, 21, 23, 31, 32, 33, 65, 67, 72, 73, 75, 77)
TNFR_PATCH_B = (85, 86, 87, 88, 89, 90, 91, 92, 97, 110, 113, 115, 135, 136, 137, 143, 144, 145, 146, 147, 149)
TNFR_CORE_ALL = tuple(sorted(set(TNFR_PATCH_A) | set(TNFR_PATCH_B)))
VHH3_ADA_RIM = (20, 21, 22, 23, 24, 25, 65, 66, 67, 68, 70, 104, 105, 107, 110, 111, 137, 138, 139, 140, 141, 142)


def _ca_map(chain: gemmi.Chain, valid_nums: set[int] | None = None) -> dict[int, np.ndarray]:
    out = {}
    for res in chain:
        if res.entity_type != gemmi.EntityType.Polymer:
            continue
        rnum = int(res.seqid.num)
        if valid_nums is not None and rnum not in valid_nums:
            continue
        ca = res.find_atom("CA", "*")
        if ca is not None:
            out[rnum] = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64)
    return out


def _heavy_points(chain: gemmi.Chain) -> np.ndarray:
    pts = [
        [a.pos.x, a.pos.y, a.pos.z]
        for r in chain
        if r.entity_type == gemmi.EntityType.Polymer
        for a in r
        if not a.is_hydrogen()
    ]
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    p_c = P.mean(axis=0)
    q_c = Q.mean(axis=0)
    P0, Q0 = P - p_c, Q - q_c
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0]) @ U.T
    aligned = (P - p_c) @ R.T + q_c
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=-1))))
    return R, p_c, q_c, rmsd


def load_crystal(pdb_path: Path = WT_PDB) -> dict:
    st = gemmi.read_structure(str(pdb_path))
    m0 = st[0]
    chains = {}
    ca_maps = {}
    for cname in ("A", "B", "C"):
        ch = m0[cname]
        chains[cname] = _heavy_points(ch)
        ca_maps[cname] = _ca_map(ch)
    return {"chains": chains, "ca": ca_maps}


def pose_vs_crystal(struct_path: Path, xtal: dict | None = None, binder_chain: str = "D") -> dict:
    if xtal is None:
        xtal = load_crystal()
    st = gemmi.read_structure(str(struct_path))
    m0 = st[0]
    p_chains = [ch.name for ch in m0 if ch.name != binder_chain][:3]
    b_heavy = _heavy_points(m0[binder_chain])
    b_ca_dict = _ca_map(m0[binder_chain])
    b_ca = np.array(list(b_ca_dict.values()), dtype=np.float64) if b_ca_dict else np.zeros((0, 3))

    p_ca = {c: _ca_map(m0[c]) for c in p_chains}
    p_heavy = {c: _heavy_points(m0[c]) for c in p_chains}

    cands = []
    xtal_names = ("A", "B", "C")
    for perm in itertools.permutations(p_chains, 3):
        P_pts, Q_pts = [], []
        for pc, xc in zip(perm, xtal_names):
            common = sorted(set(p_ca[pc]) & set(xtal["ca"][xc]))
            for k in common:
                P_pts.append(p_ca[pc][k])
                Q_pts.append(xtal["ca"][xc][k])
        P_arr = np.asarray(P_pts, dtype=np.float64)
        Q_arr = np.asarray(Q_pts, dtype=np.float64)
        R, p_c, q_c, rmsd = _kabsch(P_arr, Q_arr)
        b_rot = (b_heavy - p_c) @ R.T + q_c if len(b_heavy) else b_heavy
        # Measure binder distance to each of the 3 aligned target chains
        dists = []
        clash_counts = []
        for pc, xc in zip(perm, xtal_names):
            xh = xtal["chains"][xc]
            if len(b_rot) and len(xh):
                d2 = np.sum((b_rot[:, None, :] - xh[None, :, :]) ** 2, axis=-1)
                dmin = float(np.sqrt(d2.min()))
                c25 = int(np.sum(np.sqrt(d2.min(axis=1)) < 2.5))
            else:
                dmin, c25 = 99.9, 0
            dists.append(dmin)
            clash_counts.append(c25)
        cands.append((rmsd, perm, dists, clash_counts, R, p_c, q_c))

    # Pick rigid trimer alignment with lowest RMSD and rank chains by contact proximity (closest = A, 2nd = B, farthest = C)
    best_rmsd, best_perm, best_dists, best_clashes, R, p_c, q_c = min(cands, key=lambda x: x[0])
    # Also check permutation with RMSD < 4.5 A that maximizes farthest 3rd chain distance
    valid_cands = [c for c in cands if c[0] < 4.5] or [min(cands, key=lambda x: x[0])]
    best = max(valid_cands, key=lambda x: (max(x[2]), -x[0]))
    best_rmsd, best_perm, best_dists, best_clashes, R, p_c, q_c = best

    # Map uncontacted (farthest) chain as C for steric tracking
    order_idx = sorted(range(3), key=lambda i: best_dists[i])
    c_idx = order_idx[2]
    c_chain_name = best_perm[c_idx]
    c_xtal_min = best_dists[c_idx]
    c_xtal_clash25 = best_clashes[c_idx]

    # Pred Chain C min dist directly in predicted frame
    pc_heavy = p_heavy[c_chain_name]
    if len(b_heavy) and len(pc_heavy):
        d2_pred = np.sum((b_heavy[:, None, :] - pc_heavy[None, :, :]) ** 2, axis=-1)
        c_pred_min = float(np.sqrt(d2_pred.min()))
    else:
        c_pred_min = 99.9

    # Receptor cleft hotspot contacts (< 10 A CA and < 5 A heavy across ANY of the 3 chains, plus A+B cleft)
    hot10_total = set()
    hot5_heavy = set()
    rim5_heavy = set()
    b_rot_heavy = (b_heavy - p_c) @ R.T + q_c if len(b_heavy) else b_heavy
    for pc in p_chains:
        ch_obj = m0[pc]
        for r in ch_obj:
            if r.entity_type != gemmi.EntityType.Polymer:
                continue
            rn = int(r.seqid.num)
            ca = r.find_atom("CA", "*")
            if ca is not None and len(b_ca):
                ca_xyz = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64)
                if float(np.sqrt(np.sum((b_ca - ca_xyz) ** 2, axis=-1).min())) <= 10.0 and rn in TNFR_CORE_ALL:
                    hot10_total.add(rn)
            rh = _heavy_points_res(r)
            if len(rh) and len(b_heavy):
                if float(np.sqrt(np.sum((b_heavy[:, None, :] - rh[None, :, :]) ** 2, axis=-1).min())) <= 5.0:
                    if rn in TNFR_CORE_ALL:
                        hot5_heavy.add(rn)
                    if rn in VHH3_ADA_RIM:
                        rim5_heavy.add(rn)

    n_contacted_chains = sum(1 for d in best_dists if d <= 5.0)
    if len(hot5_heavy) >= 4 and len(rim5_heavy) >= 4:
        epi_tag = "tnfr_cleft+rim"
    elif len(hot5_heavy) >= 3:
        epi_tag = "tnfr_cleft"
    elif len(rim5_heavy) >= 3:
        epi_tag = "ada_vhh3_rim"
    else:
        epi_tag = "other"

    return {
        "c3_perm": "".join(best_perm),
        "c3_trimer_rmsd_A": round(best_rmsd, 3),
        "c3_pred_chainC_min_A": round(c_pred_min, 2),
        "c3_xtal_chainC_min_A": round(c_xtal_min, 2),
        "c3_xtal_chainC_clash_2p5": int(c_xtal_clash25),
        "n_contacted_protomers": int(n_contacted_chains),
        "tnfr_hot10_n": len(hot10_total),
        "tnfr_hot5_n": len(hot5_heavy),
        "rim5_n": len(rim5_heavy),
        "epitope_tag": epi_tag,
    }


def _heavy_points_res(res: gemmi.Residue) -> np.ndarray:
    pts = [[a.pos.x, a.pos.y, a.pos.z] for a in res if not a.is_hydrogen()]
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def seq_liabilities(seq: str) -> dict[str, int]:
    s = seq.strip().upper()
    return {
        "length": len(s),
        "n_cys": s.count("C"),
        "n_NG": s.count("NG"),
        "n_DG": s.count("DG"),
        "n_DS": s.count("DS"),
        "n_NS": s.count("NS"),
        "n_NxST": sum(1 for i in range(len(s) - 2) if s[i] == "N" and s[i + 1] != "P" and s[i + 2] in "ST"),
    }
