#!/usr/bin/env python3
"""Standard Dunbrack ipSAE & structural interface/glycan-clash scoring utilities.

Works uniformly across PAE matrices + predicted coordinates from:
  - ESMFold2 (official Changjiang Cup 2026 open-team screening gate)
  - Protenix
  - Boltz-2
  - AlphaFold2 / ColabDesign

Also computes:
  - Biophysical sequence developability metrics (Cys count, net charge, pI, GRAVY,
    chemical liabilities NG/NS/DG/DS/M, homopolymers, hydrophobic patches)
  - Structural clash / proximity to IL-7Ra N-glycosylation sites (UniProt N49, N65, N151, N182)
    and C-terminal His-tag region (local >= 205), plus overlap with IL-7 native epitope.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# IL-7Ra (P16871-1 Glu21-Asp239, 1-indexed local positions)
IL7RA_GLYCAN_LOCAL = [29, 45, 131, 162, 212, 213]  # UniProt N49, N65, N151, N182, N232, N233
IL7RA_EPITOPE_LOCAL = [57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193]
IL7RA_CORE_HOTSPOTS_LOCAL = [58, 80, 139]  # B58 (V78), B80 (L100), B139 (Y159)
IL7RA_CTERM_LOCAL = list(range(205, 220))  # Near C-terminal His-tag


def calc_d0(n_res: np.ndarray | float) -> np.ndarray | float:
    """Standard Yang & Skolnick / Dunbrack d0(L) with L floor = 27 and d0 floor = 1.0 A."""
    n_clamped = np.maximum(27.0, np.asarray(n_res, dtype=np.float64))
    d0 = 1.24 * np.cbrt(n_clamped - 15.0) - 1.8
    return np.maximum(1.0, d0)


def compute_iptm_from_pae_logits(
    pae_logits: np.ndarray,
    pae_bins: np.ndarray,
    target_len: int,
    binder_len: int,
    target_first: bool = True,
) -> float:
    """Exact Yang-Skolnick interface pTM from PAE logits + bin centers (works even when PSSM=None)."""
    logits = np.asarray(pae_logits, dtype=np.float64)
    bins = np.asarray(pae_bins, dtype=np.float64)
    total = target_len + binder_len
    assert logits.shape[:2] == (total, total), f"pae_logits shape {logits.shape} != ({total},{total},B)"
    # Softmax over last axis
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    d0 = float(calc_d0(total))
    # Handle bins being either bin centers (len == n_bins) or breaks (len == n_bins - 1)
    n_bins = logits.shape[-1]
    if len(bins) == n_bins:
        bin_centers = bins
    elif len(bins) == n_bins - 1:
        step = bins[1] - bins[0]
        bin_centers = np.append(bins + 0.5 * step, bins[-1] + 0.5 * step)
    else:
        bin_centers = np.linspace(0.25, 31.75, n_bins)
    tm_per_bin = 1.0 / (1.0 + (bin_centers / d0) ** 2)
    ptm_mat = np.tensordot(probs, tm_per_bin, axes=([-1], [0]))  # (total, total)
    if target_first:
        mask = np.zeros((total, total), dtype=bool)
        mask[:target_len, target_len:] = True
        mask[target_len:, :target_len] = True
    else:
        mask = np.zeros((total, total), dtype=bool)
        mask[:binder_len, binder_len:] = True
        mask[binder_len:, :binder_len] = True
    row_sums = mask.sum(axis=-1)
    per_res = np.where(row_sums > 0, (ptm_mat * mask).sum(axis=-1) / np.maximum(1, row_sums), 0.0)
    return float(per_res.max())


def compute_ipsae_from_pae(
    pae: np.ndarray,
    target_len: int,
    binder_len: int,
    pae_cutoff: float = 10.0,
    target_first: bool = True,
) -> Dict[str, float]:
    """Compute directional and max ipSAE + mean interface PAE from full (L, L) PAE matrix.

    Follows Dunbrack's IPSAE definition (d0res mode, pae_cutoff=10.0 A):
      For directional chain1 -> chain2:
        valid(i, j) = PAE[i, j] < pae_cutoff
        n0res(i)    = sum_j valid(i, j)
        d0(i)       = max(1.0, 1.24 * cbrt(max(27, n0res(i)) - 15) - 1.8)
        ptm(i, j)   = 1 / (1 + (PAE[i, j] / d0(i))^2)
        ipSAE(i)    = mean_{j: valid(i,j)} ptm(i, j)  (0 if n0res(i) == 0)
        ipSAE_dir   = max_i ipSAE(i)

    Also returns `ipsae_d0chn` (fixed d0 using total pair length) for cross-checking.
    """
    pae = np.asarray(pae, dtype=np.float64)
    total = target_len + binder_len
    assert pae.shape == (total, total), f"PAE shape {pae.shape} != ({total}, {total})"

    if target_first:
        t_sl = slice(0, target_len)
        b_sl = slice(target_len, total)
    else:
        b_sl = slice(0, binder_len)
        t_sl = slice(binder_len, total)

    def _dir_ipsae(sub_pae: np.ndarray) -> Tuple[float, float, int]:
        valid = sub_pae < pae_cutoff
        n0res = valid.sum(axis=1)  # shape (L1,)
        d0 = calc_d0(n0res)[:, None]  # (L1, 1)
        ptm = 1.0 / (1.0 + (sub_pae / d0) ** 2)
        num = np.where(valid, ptm, 0.0).sum(axis=1)
        per_res = np.where(n0res > 0, num / np.maximum(1, n0res), 0.0)
        best_res = float(per_res.max()) if per_res.size else 0.0

        # d0chn variant (single d0 for chain pair length)
        d0_chn = float(calc_d0(total))
        ptm_chn = 1.0 / (1.0 + (sub_pae / d0_chn) ** 2)
        num_chn = np.where(valid, ptm_chn, 0.0).sum(axis=1)
        per_res_chn = np.where(n0res > 0, num_chn / np.maximum(1, n0res), 0.0)
        best_chn = float(per_res_chn.max()) if per_res_chn.size else 0.0
        n_valid_pairs = int(valid.sum())
        return best_res, best_chn, n_valid_pairs

    pae_t2b = pae[t_sl, b_sl]
    pae_b2t = pae[b_sl, t_sl]

    ipsae_t2b, ipsae_t2b_chn, n_t2b = _dir_ipsae(pae_t2b)
    ipsae_b2t, ipsae_b2t_chn, n_b2t = _dir_ipsae(pae_b2t)

    # Mean interface PAE (symmetric)
    pae_interaction = 0.5 * (float(pae_t2b.mean()) + float(pae_b2t.mean()))
    # Min-50 interface PAE (less diluted by long target)
    flat_bt = np.sort(pae_b2t.ravel())
    flat_tb = np.sort(pae_t2b.ravel())
    k = min(50, flat_bt.size)
    pae_top50 = 0.5 * (float(flat_bt[:k].mean()) + float(flat_tb[:k].mean()))

    return {
        "ipsae_max": max(ipsae_t2b, ipsae_b2t),
        "ipsae_binder_to_target": ipsae_b2t,
        "ipsae_target_to_binder": ipsae_t2b,
        "ipsae_d0chn_max": max(ipsae_t2b_chn, ipsae_b2t_chn),
        "ipsae_valid_pairs_b2t": n_b2t,
        "ipsae_valid_pairs_t2b": n_t2b,
        "pae_interaction": pae_interaction,
        "pae_interface_top50": pae_top50,
    }


def compute_interface_geometry(
    target_ca: np.ndarray,
    binder_ca: np.ndarray,
    contact_cutoff_ca: float = 10.0,
) -> Dict[str, float]:
    """Compute geometric interface metrics on CA coordinates (target 1-indexed local)."""
    # Pairwise CA distances: (L_t, L_b)
    diff = target_ca[:, None, :] - binder_ca[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))

    min_t_to_b = dmat.min(axis=1)  # (L_t,)
    min_b_to_t = dmat.min(axis=0)  # (L_b,)

    n_t_contacts = int((min_t_to_b <= contact_cutoff_ca).sum())
    n_b_contacts = int((min_b_to_t <= contact_cutoff_ca).sum())

    # Epitope overlap
    ep_idx = [p - 1 for p in IL7RA_EPITOPE_LOCAL if 0 <= p - 1 < len(target_ca)]
    n_epitope_contacts = int((min_t_to_b[ep_idx] <= contact_cutoff_ca).sum()) if ep_idx else 0
    core_idx = [p - 1 for p in IL7RA_CORE_HOTSPOTS_LOCAL if 0 <= p - 1 < len(target_ca)]
    n_core_contacts = int((min_t_to_b[core_idx] <= contact_cutoff_ca).sum()) if core_idx else 0

    # Glycan minimum CA distance (warning if < 8.0 A)
    gly_idx = [p - 1 for p in IL7RA_GLYCAN_LOCAL if 0 <= p - 1 < len(target_ca)]
    min_glycan_dist = float(min_t_to_b[gly_idx].min()) if gly_idx else 999.0
    n_glycan_clash = int((min_t_to_b[gly_idx] < 8.0).sum()) if gly_idx else 0

    # C-term His-tag proximity
    ct_idx = [p - 1 for p in IL7RA_CTERM_LOCAL if 0 <= p - 1 < len(target_ca)]
    min_cterm_dist = float(min_t_to_b[ct_idx].min()) if ct_idx else 999.0

    return {
        "n_target_ca_contacts_10A": n_t_contacts,
        "n_binder_ca_contacts_10A": n_b_contacts,
        "n_il7_epitope_contacts": n_epitope_contacts,
        "n_core_hotspot_contacts": n_core_contacts,
        "min_glycan_ca_dist": round(min_glycan_dist, 2),
        "n_glycan_clashes_8A": n_glycan_clash,
        "min_cterm_ca_dist": round(min_cterm_dist, 2),
    }


def kabsch_target_aligned_binder_rmsd(
    t1_ca: np.ndarray, b1_ca: np.ndarray, t2_ca: np.ndarray, b2_ca: np.ndarray
) -> float:
    """Align model 2 onto model 1 using target CA atoms (Kabsch), then compute binder CA RMSD."""
    assert t1_ca.shape == t2_ca.shape and b1_ca.shape == b2_ca.shape
    c1 = t1_ca.mean(axis=0)
    c2 = t2_ca.mean(axis=0)
    P = t2_ca - c2
    Q = t1_ca - c1
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    b2_aligned = (b2_ca - c2) @ R.T + c1
    diff = b1_ca - b2_aligned
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


# Kyte-Doolittle hydropathy
KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def compute_sequence_developability(seq: str) -> Dict[str, float]:
    """Fast sequence-based developability and expression proxies."""
    seq = seq.upper().strip()
    L = len(seq)
    n_cys = seq.count("C")
    n_met = seq.count("M")
    n_trp = seq.count("W")
    n_pro = seq.count("P")
    # Net charge at pH 7.4
    net_charge = (
        seq.count("K") + seq.count("R") + 0.1 * seq.count("H")
        - seq.count("D") - seq.count("E")
    )
    gravy = sum(KD_SCALE.get(aa, 0.0) for aa in seq) / max(1, L)
    # Chemical liability motifs
    n_deamid = sum(seq.count(m) for m in ("NG", "NS", "NT"))
    n_isom = sum(seq.count(m) for m in ("DG", "DS"))
    n_glyc_motif = sum(
        1 for i in range(L - 2)
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in ("S", "T")
    )
    # Longest hydrophobic stretch (I,L,V,F,W,Y,M)
    hydro = set("ILVFWYM")
    max_hydro_run = 0
    cur = 0
    for aa in seq:
        if aa in hydro:
            cur += 1
            if cur > max_hydro_run:
                max_hydro_run = cur
        else:
            cur = 0
    # Longest homopolymer run
    max_homo = 1
    cur = 1
    for i in range(1, L):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > max_homo:
                max_homo = cur
        else:
            cur = 1

    return {
        "length": L,
        "n_cys": n_cys,
        "n_met": n_met,
        "n_trp": n_trp,
        "n_pro": n_pro,
        "net_charge_pH74": round(net_charge, 2),
        "gravy": round(gravy, 3),
        "n_deamidation": n_deamid,
        "n_isomerization": n_isom,
        "n_nxst_sequon": n_glyc_motif,
        "max_hydro_run": max_hydro_run,
        "max_homopolymer": max_homo,
    }
