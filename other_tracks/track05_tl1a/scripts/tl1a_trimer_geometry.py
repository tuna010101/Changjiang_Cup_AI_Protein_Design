#!/usr/bin/env python3
"""Crystal-trimer clash geometry for TL1A binder poses.

Maps the two predicted WT protomers (Leu72–Leu251) onto 2RE9 chains A and B,
then measures the binder against crystal chain C and the six N-glycan sites
(Asn133 / Asn229 on chains A, B, and C). Binder residues may be written as
UNK, which the ESMFold2 gate's polymer parser drops.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
TRIMER_PDB = TRACK / "data" / "pdbs" / "tl1a_2re9_trimer_clean.pdb"
UNIPROT_START = 72
CHAIN_LEN = 180
GLYCANS = (133, 229)
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def min_dist(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    delta = a[:, None, :] - b[None, :, :]
    return float(np.sqrt(np.sum(delta * delta, axis=-1)).min())


def n_close(a: np.ndarray, b: np.ndarray, cutoff: float) -> int:
    if a.size == 0 or b.size == 0:
        return 0
    delta = a[:, None, :] - b[None, :, :]
    dist = np.sqrt(np.sum(delta * delta, axis=-1))
    return int((dist.min(axis=1) < cutoff).sum())


def kabsch_apply(mobile: np.ndarray, target: np.ndarray):
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    h = (mobile - c_m).T @ (target - c_t)
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ u.T

    def apply(pts: np.ndarray) -> np.ndarray:
        return (pts - c_m) @ rot.T + c_t

    return apply


def _heavy(residues) -> np.ndarray:
    pts = []
    for res in residues:
        for atom in res:
            if atom.element.name != "H":
                pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return np.asarray(pts, dtype=np.float64)


def _ca_uniprot(residues) -> dict[int, np.ndarray]:
    out = {}
    i = 0
    for res in residues:
        if res.name not in AA3:
            continue
        atom = res.find_atom("CA", "\0")
        if atom is None:
            continue
        out[UNIPROT_START + i] = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
        i += 1
    return out


def load_crystal():
    """2RE9 clean trimer is the observed crop, numbered in UniProt resseq (88–251)."""
    import gemmi

    st = gemmi.read_structure(str(TRIMER_PDB))
    st.remove_ligands_and_waters()
    parsed = {}
    for name in ("A", "B", "C"):
        residues = [res for res in st[0][name] if res.name in AA3]
        ca_u = {}
        heavy_u = {}
        heavy_parts = []
        for res in residues:
            u = int(res.seqid.num)
            atom = res.find_atom("CA", "\0")
            if atom is not None:
                ca_u[u] = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
            atoms = np.array(
                [[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"],
                dtype=np.float64,
            )
            heavy_u[u] = atoms
            if atoms.size:
                heavy_parts.append(atoms)
        heavy = np.concatenate(heavy_parts, axis=0) if heavy_parts else np.zeros((0, 3))
        parsed[name] = {"ca_u": ca_u, "heavy": heavy, "heavy_u": heavy_u}
        for g in GLYCANS:
            if g not in ca_u or heavy_u.get(g) is None or heavy_u[g].size == 0:
                raise RuntimeError(f"Crystal chain {name} is missing Asn{g}")
            if residues[[int(r.seqid.num) for r in residues].index(g)].name != "ASN":
                raise RuntimeError(f"Chain {name} residue {g} is not ASN")
    return parsed


def _split_chains(structure):
    wt = []
    binders = []
    for chain in structure[0]:
        std = [res for res in chain if res.name in AA3]
        seq = "".join(AA3[res.name] for res in std)
        if seq.startswith("LKGQ") and len(seq) == CHAIN_LEN:
            wt.append(chain)
        elif any(atom.element.name != "H" for res in chain for atom in res):
            binders.append(chain)
    return wt, binders


def _common(rec, xtal_chain):
    pred, xtal = [], []
    for u, xyz in rec.items():
        if u in xtal_chain["ca_u"]:
            pred.append(xyz)
            xtal.append(xtal_chain["ca_u"][u])
    return np.asarray(pred, dtype=np.float64), np.asarray(xtal, dtype=np.float64)


def _pair_rmsd(chain_i, chain_j, crystal) -> tuple[float, object] | None:
    pa, xa = _common(_ca_uniprot([res for res in chain_i if res.name in AA3]), crystal["A"])
    pb, xb = _common(_ca_uniprot([res for res in chain_j if res.name in AA3]), crystal["B"])
    if pa.shape[0] < 50 or pb.shape[0] < 50:
        return None
    mobile = np.concatenate([pa, pb], axis=0)
    target = np.concatenate([xa, xb], axis=0)
    apply = kabsch_apply(mobile, target)
    aligned = apply(mobile)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    return rmsd, apply


def pose_vs_crystal(structure, crystal, chain_c_cut: float = 3.0, glycan_cut: float = 3.0) -> dict:
    """Place the binder on crystal chain C via the WT pair it actually contacts.

    Chai-1 has no template, so three identical TL1A copies are not chain-ordered.
    The contacted pair is the two protomers with the smallest heavy-atom approach
    to the binder. Of the two ways to map that pair onto 2RE9 A/B, the lower
    CA RMSD is kept. Templated Boltz poses still resolve to chains B/C.
    """
    wt, binders = _split_chains(structure)
    out = {
        "n_target_chains": len(wt),
        "n_binder_chains": len(binders),
        "chain_C_min_dist": None,
        "chain_C_clash_n_2p2": 0,
        "glycan_min_dist": None,
        "align_rmsd_AB": None,
        "mapped_chains": "",
        "trimer_compatible": False,
        "geometry_note": "",
    }
    if len(wt) < 2 or len(binders) != 1:
        out["geometry_note"] = f"targets={len(wt)} binders={len(binders)}"
        return out
    binder_h = _heavy(list(binders[0]))
    approaches = []
    for chain in wt:
        approaches.append((min_dist(binder_h, _heavy(list(chain))), chain.name, chain))
    approaches.sort(key=lambda item: item[0])
    contacted = [item[2] for item in approaches[:2]]
    best = None
    for chain_i, chain_j in (contacted, list(reversed(contacted))):
        fitted = _pair_rmsd(chain_i, chain_j, crystal)
        if fitted is None:
            continue
        rmsd, apply = fitted
        if best is None or rmsd < best[0]:
            best = (rmsd, apply, f"{chain_i.name}{chain_j.name}")
    if best is None:
        out["geometry_note"] = "too few common CA atoms"
        return out
    rmsd, apply, mapping = best
    moved = apply(binder_h)
    chain_c = min_dist(moved, crystal["C"]["heavy"])
    out["align_rmsd_AB"] = round(rmsd, 3)
    out["mapped_chains"] = mapping
    out["chain_C_min_dist"] = round(chain_c, 2)
    out["chain_C_clash_n_2p2"] = n_close(moved, crystal["C"]["heavy"], 2.2)
    gly = []
    for chain_name in ("A", "B", "C"):
        for g in GLYCANS:
            atoms = crystal[chain_name]["heavy_u"].get(g)
            if atoms is not None and len(atoms):
                gly.append(min_dist(moved, atoms))
    if gly:
        out["glycan_min_dist"] = round(float(min(gly)), 2)
    cc = out["chain_C_min_dist"]
    gd = out["glycan_min_dist"]
    out["trimer_compatible"] = (
        cc is not None and gd is not None and float(cc) >= chain_c_cut and float(gd) >= glycan_cut
    )
    return out
