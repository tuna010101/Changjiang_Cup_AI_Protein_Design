#!/usr/bin/env python3
"""Multi-PDB IL-7Rα conformer landscape and 53×9 binder pairing.

CPU only. Never prints amino-acid sequences, tokens, or session ids.
Primary transplant is a rigid-core Cα alignment (construct 17–209 excluding
loops 45–47 / 77–83 / 138–141). A second transplant superposes the 16 IL-7
epitope Cα atoms. Landscape RMSD definitions match the 3UP1 audit:
full-core Kabsch on shared 17–209 Cα, epitope Kabsch on the 16 contact
residues, hotspot Cα shifts in that epitope frame (3UP1 chain B Tyr139 = 3.96 Å).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path("/root/autodl-tmp/changjiang")
PANEL = ROOT / "runs/portfolio_nov30/multi_pdb_panel"
PDB_DIR = PANEL / "pdbs"
MANIFEST = ROOT / "runs/portfolio_nov30/manifest_51.tsv"
FASTA = ROOT / "runs/portfolio_nov30/p1_pool_53.fasta"
CONSTRUCT_FASTA = ROOT / "data/target/IL7Ra_21_239.fasta"
OUT_LANDSCAPE = PANEL / "receptor_conformers_landscape.tsv"
OUT_PAIRS = PANEL / "multipdb_pairing_53x9.tsv"
OUT_SUMMARY = PANEL / "multipdb_candidate_summary_53.tsv"
CARD_DIR = PANEL / "candidate_cards"

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}
EPI = [31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193]
HOT = (58, 80, 139)
HOT_NAME = {58: "V58", 80: "L80", 139: "Y139"}
LOOPS = {"45_47": list(range(45, 48)), "77_83": list(range(77, 84)), "138_141": list(range(138, 142))}
LOOP_SET = set(LOOPS["45_47"]) | set(LOOPS["77_83"]) | set(LOOPS["138_141"])
GLY_SITES = (29, 45, 131, 162)
FULL_LO, FULL_HI = 17, 209
BACKBONE = {"N", "CA", "C", "O", "OXT"}
HYDRO = set("AVLIMFWP")
HYDROPHILIC = set("STNQYCG")
POS = set("KRH")
NEG = set("DE")
RING_ATOMS = {
    "F": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "Y": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "W": ["CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
}
CARBOXYL = {("D", "OD1"), ("D", "OD2"), ("E", "OE1"), ("E", "OE2")}
CATION = {("K", "NZ"), ("R", "NH1"), ("R", "NH2")}
SIGMA = {"C": 3.8, "N": 3.5, "O": 3.4, "S": 4.0}
PRIORITY = [1, 6, 2, 42, 47, 24, 45, 26, 10, 17, 21, 178, 38, 203, 90, 44, 171, 41, 211, 74, 145, 105]
CONFORMER_SPEC = [
    ("3DI3_B_WT_I66", "3DI3_B_WT_I66.pdb", "B", 0),
    ("3DI2_B", "3DI2.pdb", "B", 0),
    ("3DI2_D", "3DI2.pdb", "D", 0),
    ("3UP1_A", "3UP1.pdb", "A", 0),
    ("3UP1_B", "3UP1.pdb", "B", 0),
    ("5J11_B", "5J11.pdb", "B", -20),
    ("7OPB_A", "7OPB.pdb", "A", -20),
    ("6P50_C", "6P50.pdb", "C", 0),
    ("6P67_G", "6P67.pdb", "G", 0),
]
HOLO = {"3DI3_B_WT_I66", "3DI2_B", "3DI2_D"}
APO_PEN = ("3UP1_A", "3UP1_B", "5J11_B", "7OPB_A")
RISK_SET = {"3UP1_B", "5J11_B", "6P50_C", "6P67_G"}


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    name = None
    buf: list[str] = []
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = ln[1:].split()[0]
            buf = []
        else:
            buf.append(ln)
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items


def isoelectric_point(seq: str) -> float:
    if not seq:
        return float("nan")
    pos_pk = {"K": 10.0, "R": 12.0, "H": 5.98}
    neg_pk = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
    pk_n = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
    pk_c = {"D": 4.55, "E": 4.75}
    nterm = pk_n.get(seq[0], 7.5)
    cterm = pk_c.get(seq[-1], 3.55)
    counts = {aa: seq.count(aa) for aa in "KRHDECY"}

    def charge(ph: float) -> float:
        positive = 1.0 / (10 ** (ph - nterm) + 1.0)
        for aa, pka in pos_pk.items():
            positive += counts[aa] / (10 ** (ph - pka) + 1.0)
        negative = 1.0 / (10 ** (cterm - ph) + 1.0)
        for aa, pka in neg_pk.items():
            negative += counts[aa] / (10 ** (pka - ph) + 1.0)
        return positive - negative

    lo, hi = 1.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if charge(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def max_hydro_run(seq: str) -> int:
    best = cur = 0
    for aa in seq:
        if aa in set("ILVFWYM"):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def sequence_numbers(seq: str) -> dict:
    length = max(1, len(seq))
    net = seq.count("K") + seq.count("R") + 0.1 * seq.count("H") - seq.count("D") - seq.count("E")
    gravy = sum({
        "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
        "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
        "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
    }.get(aa, 0.0) for aa in seq) / length
    return {
        "length_seq": len(seq),
        "pI": round(isoelectric_point(seq), 3),
        "net_charge_pH74": round(net, 2),
        "gravy": round(gravy, 3),
        "max_hydro_run": max_hydro_run(seq),
    }


def resolution_of(path: Path) -> float:
    for ln in path.read_text(errors="replace").splitlines():
        if ln.startswith("REMARK   2 RESOLUTION."):
            for tok in ln.replace("A", " ").split():
                try:
                    return float(tok)
                except ValueError:
                    continue
    return float("nan")


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Return R, cP, cQ so (P - cP) @ R.T + cQ aligns P onto Q."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _, Vt = np.linalg.svd(H)
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    if d == 0.0:
        d = 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cP, cQ


def apply_rt(X: np.ndarray, R, cP, cQ) -> np.ndarray:
    return (X - cP) @ R.T + cQ


def stack_ca(ca: dict, keys: list[int]) -> np.ndarray:
    return np.stack([ca[k] for k in keys])


def fit_rmsd(ca_ref: dict, ca_mob: dict, keys: list[int]):
    P = stack_ca(ca_ref, keys)
    Q = stack_ca(ca_mob, keys)
    R, cP, cQ = kabsch(P, Q)
    diff = apply_rt(P, R, cP, cQ) - Q
    rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rms, R, cP, cQ


def ca_devs(ca_ref, ca_mob, R, cP, cQ, keys) -> dict:
    out = {}
    for k in keys:
        if k in ca_ref and k in ca_mob:
            out[k] = float(np.linalg.norm(apply_rt(ca_ref[k], R, cP, cQ) - ca_mob[k]))
    return out


def sidechain_rmsd(sc_ref, sc_mob, res, R, cP, cQ):
    if res not in sc_ref or res not in sc_mob:
        return None, 0
    names = sorted(set(sc_ref[res]) & set(sc_mob[res]))
    if not names:
        return None, 0
    P = apply_rt(np.stack([sc_ref[res][n] for n in names]), R, cP, cQ)
    Q = np.stack([sc_mob[res][n] for n in names])
    diff = P - Q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))), len(names)


class Bundle:
    def __init__(self, xyz, res, aa, aname, elem):
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.res = np.asarray(res, dtype=np.int32)
        self.aa = np.asarray(aa, dtype="U1")
        self.aname = np.asarray(aname, dtype="U4")
        self.elem = np.asarray(elem, dtype="U2")
        self.n = int(self.xyz.shape[0])
        self.is_ca = self.aname == "CA"
        self.is_side = ~np.isin(self.aname, list(BACKBONE))
        self.is_n = self.elem == "N"
        self.is_o = self.elem == "O"
        self.q = np.zeros(self.n, dtype=np.float64)
        for i, (a, name) in enumerate(zip(self.aa, self.aname)):
            if a == "D" and name in ("OD1", "OD2"):
                self.q[i] = -0.5
            elif a == "E" and name in ("OE1", "OE2"):
                self.q[i] = -0.5
            elif a == "K" and name == "NZ":
                self.q[i] = 1.0
            elif a == "R" and name in ("NH1", "NH2"):
                self.q[i] = 0.5
        self.sig = np.array([SIGMA.get(e, 3.6) for e in self.elem], dtype=np.float64)
        self.aa_of = {}
        self.sc_xyz = {}
        self.rings = []
        grouped: dict[int, list[int]] = {}
        for i, r in enumerate(self.res.tolist()):
            grouped.setdefault(int(r), []).append(i)
            self.aa_of[int(r)] = str(self.aa[i])
        for r, idxs in grouped.items():
            aa = self.aa_of[r]
            sc = {}
            name_to_i = {}
            for i in idxs:
                name = str(self.aname[i])
                name_to_i[name] = i
                if name not in BACKBONE:
                    sc[name] = self.xyz[i]
            if sc:
                self.sc_xyz[r] = sc
            if aa in RING_ATOMS:
                ring_idx = [name_to_i[n] for n in RING_ATOMS[aa] if n in name_to_i]
                if len(ring_idx) >= 5:
                    pts = self.xyz[ring_idx]
                    c = pts.mean(axis=0)
                    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
                    normal = vt[-1]
                    nrm = np.linalg.norm(normal)
                    if nrm > 0:
                        normal = normal / nrm
                    self.rings.append((r, aa, c, normal))

    def ca_dict(self) -> dict:
        return {int(self.res[i]): self.xyz[i].copy() for i in np.where(self.is_ca)[0]}

    def subset_res(self, residues: set[int]) -> np.ndarray:
        return self.xyz[np.isin(self.res, list(residues))]


def _skip_h(elem: str, aname: str) -> bool:
    return elem in ("H", "D") or (elem == "" and aname.startswith("H"))


def parse_pdb_chain(path: Path, chain: str, offset: int) -> Bundle:
    xyz, res, aa, aname, elem = [], [], [], [], []
    seen = set()
    for ln in path.read_text(errors="replace").splitlines():
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM"):
            continue
        if len(ln) < 54 or ln[21] != chain:
            continue
        alt = ln[16]
        if alt not in (" ", "A"):
            continue
        name = ln[12:16].strip()
        el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not el and name:
            el = name[0]
        if _skip_h(el, name):
            continue
        if ln[26] not in (" ", ""):
            continue
        rs = int(ln[22:26]) + offset
        if not (1 <= rs <= 219):
            continue
        key = (rs, name)
        if key in seen:
            continue
        seen.add(key)
        resname = ln[17:20].strip()
        letter = AA3.get(resname)
        if letter is None:
            continue
        xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        res.append(rs)
        aa.append(letter)
        aname.append(name)
        elem.append(el if el in SIGMA or el in ("C", "N", "O", "S") else (el[:1] or "C"))
    if not xyz:
        raise RuntimeError(f"no atoms {path.name} chain {chain}")
    return Bundle(xyz, res, aa, aname, elem)


def parse_nag(path: Path) -> dict[int, np.ndarray]:
    """Map 3DI3 NAG heavy atoms onto construct glycosylation sites by chain."""
    groups: dict[tuple[str, int], list[np.ndarray]] = {}
    nd2 = {}
    for ln in path.read_text(errors="replace").splitlines():
        if ln.startswith("HETATM") and ln[17:20].strip() == "NAG":
            name = ln[12:16].strip()
            el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
            if _skip_h(el, name):
                continue
            ch = ln[21]
            rs = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            groups.setdefault((ch, rs), []).append(xyz)
        elif ln.startswith("ATOM") and ln[21] == "B" and ln[12:16].strip() == "ND2":
            rs = int(ln[22:26])
            if rs in GLY_SITES:
                nd2[rs] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
    chain_to_site = {}
    for site, xyz in nd2.items():
        best = None
        for (ch, rs), pts in groups.items():
            d = min(float(np.linalg.norm(p - xyz)) for p in pts)
            if best is None or d < best[0]:
                best = (d, ch)
        if best and best[0] < 3.0:
            chain_to_site[best[1]] = site
    by_site: dict[int, list[np.ndarray]] = {s: [] for s in (29, 45, 131)}
    for (ch, _rs), pts in groups.items():
        site = chain_to_site.get(ch)
        if site in by_site:
            by_site[site].extend(pts)
    out = {s: np.stack(pts) for s, pts in by_site.items() if pts}
    if set(out) != {29, 45, 131}:
        raise RuntimeError(f"NAG site assignment incomplete: {sorted(out)}")
    return out


def parse_sidechain_only(path: Path, chain: str, offset: int, residues: set[int]) -> dict[int, dict[str, np.ndarray]]:
    sc: dict[int, dict[str, np.ndarray]] = {}
    seen = set()
    for ln in path.read_text(errors="replace").splitlines():
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM") or ln[21] != chain:
            continue
        if ln[16] not in (" ", "A"):
            continue
        name = ln[12:16].strip()
        if name in BACKBONE:
            continue
        el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if _skip_h(el, name):
            continue
        local = int(ln[22:26]) + offset
        if local not in residues:
            continue
        key = (local, name)
        if key in seen:
            continue
        seen.add(key)
        sc.setdefault(local, {})[name] = np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64
        )
    return sc


def parse_cif(path: Path, construct: str) -> tuple[Bundle, Bundle, int]:
    cols: list[str] = []
    rows = []
    in_atom = False
    for raw in path.read_text(errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split(".", 1)[1])
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            rows.append(dict(zip(cols, toks)))
        elif in_atom and s.startswith("#"):
            in_atom = False
    if not rows or "Cartn_x" not in cols:
        raise RuntimeError(f"cif atom_site missing: {path.name}")
    per_chain: dict[str, list] = {}
    seen = set()
    for row in rows:
        if row.get("group_PDB", "ATOM") != "ATOM":
            continue
        alt = row.get("label_alt_id", ".")
        if alt not in (".", "?", "A"):
            continue
        name = row.get("label_atom_id") or row.get("auth_atom_id") or ""
        el = (row.get("type_symbol") or "").upper()
        if _skip_h(el, name):
            continue
        ch = row.get("auth_asym_id") or row.get("label_asym_id") or "A"
        if ch in (".", "?"):
            ch = row.get("label_asym_id") or "A"
        seq_s = row.get("label_seq_id", ".")
        if seq_s in (".", "?"):
            seq_s = row.get("auth_seq_id", "0")
        resname = row.get("label_comp_id") or row.get("auth_comp_id") or ""
        letter = AA3.get(resname)
        if letter is None:
            continue
        rs = int(float(seq_s))
        key = (ch, rs, name)
        if key in seen:
            continue
        seen.add(key)
        xyz = [float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])]
        per_chain.setdefault(ch, []).append((rs, letter, name, el if el else name[:1], xyz))

    def match_score(recs) -> int:
        ca = {rs: let for rs, let, name, _el, _xyz in recs if name == "CA"}
        return sum(1 for i, a in ca.items() if 1 <= i <= 219 and construct[i - 1] == a)

    if not per_chain:
        raise RuntimeError(f"no polymer atoms {path.name}")
    target_ch = max(per_chain, key=lambda c: match_score(per_chain[c]))
    n_match = match_score(per_chain[target_ch])
    if n_match < 210:
        raise RuntimeError(f"target map fail {path.name} chain {target_ch} matches={n_match}")
    binder_items = [(c, recs) for c, recs in per_chain.items() if c != target_ch]
    if not binder_items:
        raise RuntimeError(f"no binder chain {path.name}")
    binder_ch, binder_recs = max(binder_items, key=lambda kv: sum(1 for r in kv[1] if r[2] == "CA"))
    def to_bundle(recs) -> Bundle:
        return Bundle(
            [r[4] for r in recs],
            [r[0] for r in recs],
            [r[1] for r in recs],
            [r[2] for r in recs],
            [r[3] for r in recs],
        )
    target = to_bundle(per_chain[target_ch])
    binder = to_bundle(binder_recs)
    return target, binder, n_match


def shared_span(ca_a: dict, ca_b: dict, exclude=()) -> list[int]:
    ex = set(exclude)
    return [i for i in range(FULL_LO, FULL_HI + 1) if i in ca_a and i in ca_b and i not in ex]


def loop_stats(devs: dict, keys: list[int]) -> tuple[float, float, int]:
    vals = [devs[k] for k in keys if k in devs]
    if not vals:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), float(np.max(vals)), len(vals)


def build_landscape(conformers: dict, ref_name: str) -> pd.DataFrame:
    names = [s[0] for s in CONFORMER_SPEC]
    ref = conformers[ref_name]
    rows = []
    # Precompute pairwise epitope and full-core RMSD.
    epi_rmsd = {a: {} for a in names}
    epi_n = {a: {} for a in names}
    for i, a in enumerate(names):
        for b in names[i:]:
            keys = [k for k in EPI if k in conformers[a]["ca"] and k in conformers[b]["ca"]]
            if len(keys) >= 3:
                rms, _, _, _ = fit_rmsd(conformers[a]["ca"], conformers[b]["ca"], keys)
            else:
                rms = float("nan")
            epi_rmsd[a][b] = epi_rmsd[b][a] = rms
            epi_n[a][b] = epi_n[b][a] = len(keys)
    for name in names:
        mob = conformers[name]
        full_keys = shared_span(ref["ca"], mob["ca"])
        rigid_keys = shared_span(ref["ca"], mob["ca"], LOOP_SET)
        epi_keys = [k for k in EPI if k in ref["ca"] and k in mob["ca"]]
        rms_full, Rg, cPg, cQg = fit_rmsd(ref["ca"], mob["ca"], full_keys)
        rms_epi, Re, cPe, cQe = fit_rmsd(ref["ca"], mob["ca"], epi_keys)
        _, Rr, cPr, cQr = fit_rmsd(ref["ca"], mob["ca"], rigid_keys)
        dev_g = ca_devs(ref["ca"], mob["ca"], Rg, cPg, cQg, HOT)
        dev_e = ca_devs(ref["ca"], mob["ca"], Re, cPe, cQe, HOT + (138,))
        dev_rigid = ca_devs(ref["ca"], mob["ca"], Rr, cPr, cQr, [k for ks in LOOPS.values() for k in ks])
        row = {
            "conformer": name,
            "pdb_file": mob["pdb_file"],
            "chain": mob["chain"],
            "author_to_construct_offset": mob["offset"],
            "resolution_A": mob["resolution"],
            "res46_aa": mob["aa_of"].get(46, ""),
            "n_ca_mapped": len(mob["ca"]),
            "n_full_core_shared": len(full_keys),
            "n_rigid_core_shared": len(rigid_keys),
            "rmsd_full_core_ca": rms_full,
            "rmsd_epi16_ca": rms_epi,
            "n_epi16_shared": len(epi_keys),
            "loop_frame": "rigid_core_excluding_45-47_77-83_138-141",
            "hotspot_shift_frame": "epi16_superposition",
        }
        for res, tag in HOT_NAME.items():
            sc_g, n_g = sidechain_rmsd(ref["sc"], mob["sc"], res, Rg, cPg, cQg)
            sc_e, n_e = sidechain_rmsd(ref["sc"], mob["sc"], res, Re, cPe, cQe)
            row[f"ca_dev_global_{tag}"] = dev_g.get(res, float("nan"))
            row[f"sc_rmsd_global_{tag}"] = sc_g if sc_g is not None else float("nan")
            row[f"ca_dev_epi_frame_{tag}"] = dev_e.get(res, float("nan"))
            row[f"sc_rmsd_epi_frame_{tag}"] = sc_e if sc_e is not None else float("nan")
            row[f"n_sc_atoms_{tag}"] = n_e or n_g
        row["ca_dev_epi_frame_K138"] = dev_e.get(138, float("nan"))
        for tag, keys in LOOPS.items():
            mean_v, max_v, n = loop_stats(dev_rigid, keys)
            row[f"loop_{tag}_mean_ca"] = mean_v
            row[f"loop_{tag}_max_ca"] = max_v
            row[f"loop_{tag}_n"] = n
        for other in names:
            row[f"epi_rmsd_vs_{other}"] = epi_rmsd[name][other]
            row[f"epi_n_vs_{other}"] = epi_n[name][other]
        rows.append(row)
    return pd.DataFrame(rows)


def _idx_where(bundle: Bundle, pairs: set[tuple[str, str]]) -> np.ndarray:
    idx = [i for i, (a, n) in enumerate(zip(bundle.aa.tolist(), bundle.aname.tolist())) if (a, n) in pairs]
    return np.asarray(idx, dtype=np.int32)


def _salt_pairs(b: Bundle, r: Bundle, bi: np.ndarray, ri: np.ndarray, bj: np.ndarray, rj: np.ndarray) -> list[tuple[int, str, int, str]]:
    found = []
    if len(bi) and len(ri):
        d = cdist(b.xyz[bi], r.xyz[ri])
        ii, jj = np.where(d <= 4.0)
        for a, c in zip(ii.tolist(), jj.tolist()):
            br, rr = int(b.res[bi[a]]), int(r.res[ri[c]])
            found.append((br, str(b.aa_of[br]), rr, str(r.aa_of[rr])))
    if len(bj) and len(rj):
        d = cdist(b.xyz[bj], r.xyz[rj])
        ii, jj = np.where(d <= 4.0)
        for a, c in zip(ii.tolist(), jj.tolist()):
            br, rr = int(b.res[bj[a]]), int(r.res[rj[c]])
            found.append((br, str(b.aa_of[br]), rr, str(r.aa_of[rr])))
    uniq = []
    seen = set()
    for item in found:
        if item in seen:
            continue
        seen.add(item)
        uniq.append(item)
    return uniq


def _ring_contacts(b: Bundle, r: Bundle) -> tuple[int, int, list[str]]:
    stacks = 0
    cations = 0
    notes = []
    for br, _ba, bc, bn in b.rings:
        for rr, _ra, rc, rn in r.rings:
            dist = float(np.linalg.norm(bc - rc))
            if dist > 6.0 or dist < 1.0:
                continue
            cos = abs(float(np.dot(bn, rn)))
            if cos >= 0.7 or cos <= 0.35:
                stacks += 1
                if rr in HOT:
                    kind = "stack" if cos >= 0.7 else "tstack"
                    notes.append(f"{HOT_NAME[rr]}:{kind}:b{br}{b.aa_of.get(br, '')}")
    cat_b = [(int(b.res[i]), b.xyz[i]) for i in range(b.n) if (str(b.aa[i]), str(b.aname[i])) in CATION or (str(b.aa[i]) == "H" and str(b.aname[i]) in ("ND1", "NE2"))]
    cat_r = [(int(r.res[i]), r.xyz[i]) for i in range(r.n) if (str(r.aa[i]), str(r.aname[i])) in CATION or (str(r.aa[i]) == "H" and str(r.aname[i]) in ("ND1", "NE2"))]
    seen_cp = set()
    for br, xyz in cat_b:
        for rr, _aa, rc, _rn in r.rings:
            dist = float(np.linalg.norm(xyz - rc))
            if 3.0 <= dist <= 6.0:
                key = (br, rr, "br")
                if key not in seen_cp:
                    seen_cp.add(key)
                    cations += 1
                    if rr in HOT:
                        notes.append(f"{HOT_NAME.get(rr, '')}:cationpi:b{br}{b.aa_of.get(br, '')}")
    for rr, xyz in cat_r:
        for br, _aa, bc, _bn in b.rings:
            dist = float(np.linalg.norm(xyz - bc))
            if 3.0 <= dist <= 6.0:
                key = (br, rr, "rb")
                if key not in seen_cp:
                    seen_cp.add(key)
                    cations += 1
                    if rr in HOT:
                        notes.append(f"{HOT_NAME.get(rr, '')}:cationpi_from_rec:b{br}{b.aa_of.get(br, '')}")
    return stacks, cations, notes


def _aro_near_sidechain(rings, sc_xyz: dict, res: int, cutoff=6.0) -> int:
    pts = sc_xyz.get(res)
    if not pts:
        return 0
    arr = np.stack(list(pts.values()))
    n = 0
    for _br, aa, c, _n in rings:
        if aa not in RING_ATOMS:
            continue
        d = np.linalg.norm(arr - c, axis=1).min()
        if d <= cutoff:
            n += 1
    return int(n)


def min_dist_to_points(xyz: np.ndarray, pts: np.ndarray) -> float:
    if xyz.size == 0 or pts.size == 0:
        return float("nan")
    return float(cdist(xyz, pts).min())


def score_pose(binder: Bundle, receptor: Bundle, nag_by_site: dict[int, np.ndarray], ile_sc: np.ndarray, thr_sc: np.ndarray) -> dict:
    d = cdist(binder.xyz, receptor.xyz)
    min_heavy = float(d.min()) if d.size else float("nan")
    n_severe = int((d < 2.2).sum())
    b_ca = np.where(binder.is_ca)[0]
    r_ca = np.where(receptor.is_ca)[0]
    n_ca_clash = int((cdist(binder.xyz[b_ca], receptor.xyz[r_ca]) < 3.5).sum()) if len(b_ca) and len(r_ca) else 0
    min_b = d.min(axis=1)
    min_r = d.min(axis=0)
    b_contact_res = sorted({int(binder.res[i]) for i in np.where(min_b <= 4.5)[0]})
    r_contact_res = sorted({int(receptor.res[i]) for i in np.where(min_r <= 4.5)[0]})

    def composition(res_list, aa_of):
        hydro = phil = pos = neg = 0
        q = 0.0
        for rs in res_list:
            a = aa_of.get(rs, "")
            if a in HYDRO:
                hydro += 1
            elif a in HYDROPHILIC:
                phil += 1
            elif a in POS:
                pos += 1
            elif a in NEG:
                neg += 1
            if a in ("K", "R"):
                q += 1.0
            elif a == "H":
                q += 0.1
            elif a in ("D", "E"):
                q -= 1.0
        return len(res_list), hydro, phil, pos, neg, q

    b_n, b_h, b_p, b_pos, b_neg, b_q = composition(b_contact_res, binder.aa_of)
    r_n, r_h, r_p, r_pos, r_neg, r_q = composition(r_contact_res, receptor.aa_of)

    epi_present = [k for k in EPI if k in receptor.aa_of]
    epi_hit = []
    for k in epi_present:
        mask = receptor.res == k
        if not np.any(mask):
            continue
        if float(d[:, mask].min()) <= 4.5:
            epi_hit.append(k)
    hot_min = {}
    hot_hit = {}
    n_present = 0
    for res in HOT:
        mask = receptor.res == res
        if not np.any(mask):
            hot_min[res] = float("nan")
            hot_hit[res] = 0
            continue
        n_present += 1
        md = float(d[:, mask].min())
        hot_min[res] = md
        hot_hit[res] = int(md <= 4.5)
    hotspots_hit = int(sum(hot_hit.values()))

    b_carb = _idx_where(binder, CARBOXYL)
    r_cat = _idx_where(receptor, CATION)
    b_cat = _idx_where(binder, CATION)
    r_carb = _idx_where(receptor, CARBOXYL)
    salts = _salt_pairs(binder, receptor, b_carb, r_cat, b_cat, r_carb)
    salt_s = ";".join(f"b{br}{ba}-r{rr}{ra}" for br, ba, rr, ra in salts[:12])

    b_no = np.where(binder.is_n | binder.is_o)[0]
    r_no = np.where(receptor.is_n | receptor.is_o)[0]
    if len(b_no) and len(r_no):
        dno = cdist(binder.xyz[b_no], receptor.xyz[r_no])
        n_hb = int((dno <= 3.5).sum())
        ii, jj = np.where(dno <= 3.5)
        hb_res = {(int(binder.res[b_no[a]]), int(receptor.res[r_no[c]])) for a, c in zip(ii.tolist(), jj.tolist())}
        n_hb_res = len(hb_res)
    else:
        n_hb = 0
        n_hb_res = 0

    n_stack, n_cat, aro_notes = _ring_contacts(binder, receptor)
    v58_aro = _aro_near_sidechain(binder.rings, receptor.sc_xyz, 58)
    l80_aro = _aro_near_sidechain(binder.rings, receptor.sc_xyz, 80)
    y139_stack = sum(1 for n in aro_notes if n.startswith("Y139:stack") or n.startswith("Y139:tstack"))
    y139_cp = sum(1 for n in aro_notes if n.startswith("Y139:cationpi"))

    # Charge-pair complementarity on residue pairs within 4.5 Å.
    def signed(aa: str) -> int:
        if aa in ("K", "R", "H"):
            return 1
        if aa in ("D", "E"):
            return -1
        return 0

    b_charged = {rs for rs in b_contact_res if signed(binder.aa_of.get(rs, "")) != 0}
    r_charged = {rs for rs in r_contact_res if signed(receptor.aa_of.get(rs, "")) != 0}
    n_attr = n_rep = 0
    if b_charged and r_charged:
        b_idx = np.where(np.isin(binder.res, list(b_charged)))[0]
        r_idx = np.where(np.isin(receptor.res, list(r_charged)))[0]
        if len(b_idx) and len(r_idx):
            dc = cdist(binder.xyz[b_idx], receptor.xyz[r_idx])
            ii, jj = np.where(dc <= 4.5)
            seen = set()
            for a, c in zip(ii.tolist(), jj.tolist()):
                br = int(binder.res[b_idx[a]])
                rr = int(receptor.res[r_idx[c]])
                key = (br, rr)
                if key in seen:
                    continue
                seen.add(key)
                prod = signed(binder.aa_of[br]) * signed(receptor.aa_of[rr])
                if prod < 0:
                    n_attr += 1
                elif prod > 0:
                    n_rep += 1
    if n_attr + n_rep == 0:
        comp_index = float("nan")
        if abs(b_q) < 0.5 and abs(r_q) < 0.5:
            comp_class = "neutral"
        elif b_q * r_q < 0:
            comp_class = "complementary"
        else:
            comp_class = "same_sign"
    else:
        comp_index = n_attr / (n_attr + n_rep)
        comp_class = "complementary" if comp_index >= 0.6 else ("mixed" if comp_index >= 0.4 else "same_sign")

    # LJ soft + hydrophobic on pairs < 8 Å, Coulomb on charged atoms.
    sig = 0.5 * (binder.sig[:, None] + receptor.sig[None, :])
    r2 = d * d + 0.64
    inv = (sig * sig) / r2
    inv3 = inv ** 3
    inv6 = inv3 * inv3
    lj = 0.08 * (inv6 - 2.0 * inv3)
    near = d < 8.0
    lj = np.where(near, lj, 0.0)
    lj_rep = float(lj[lj > 0].sum()) if np.any(lj > 0) else 0.0
    lj_atr = float(lj[lj < 0].sum()) if np.any(lj < 0) else 0.0
    bi = np.where(np.abs(binder.q) > 0)[0]
    ri = np.where(np.abs(receptor.q) > 0)[0]
    if len(bi) and len(ri):
        dc = cdist(binder.xyz[bi], receptor.xyz[ri])
        qq = binder.q[bi][:, None] * receptor.q[ri][None, :]
        m = (dc >= 0.5) & (dc <= 12.0)
        coul = float(np.where(m, 332.0 * qq / (10.0 * np.maximum(dc, 0.5)), 0.0).sum())
    else:
        coul = 0.0
    b_hc = np.array([
        i for i in range(binder.n)
        if binder.aa[i] in HYDRO and binder.is_side[i] and binder.elem[i] == "C"
    ], dtype=np.int32)
    r_hc = np.array([
        i for i in range(receptor.n)
        if receptor.aa[i] in HYDRO and receptor.is_side[i] and receptor.elem[i] == "C"
    ], dtype=np.int32)
    if len(b_hc) and len(r_hc):
        dh = cdist(binder.xyz[b_hc], receptor.xyz[r_hc])
        m = (dh >= 3.2) & (dh <= 6.5)
        hydro_e = float(np.where(m, -0.35 * (6.5 - dh) / 3.3, 0.0).sum())
    else:
        hydro_e = 0.0

    own46 = receptor.sc_xyz.get(46)
    if own46:
        b46_min = min_dist_to_points(binder.xyz, np.stack(list(own46.values())))
    else:
        b46_min = float("nan")
    d_ile = min_dist_to_points(binder.xyz, ile_sc) if ile_sc is not None and len(ile_sc) else float("nan")
    d_thr = min_dist_to_points(binder.xyz, thr_sc) if thr_sc is not None and len(thr_sc) else float("nan")
    sensitive = 0
    if np.isfinite(d_ile) and np.isfinite(d_thr):
        closer = min(d_ile, d_thr)
        if closer <= 5.0 and abs(d_ile - d_thr) >= 0.40:
            sensitive = 1
        if (d_ile <= 4.5) != (d_thr <= 4.5) and closer <= 6.0:
            sensitive = 1
    nag_min = {}
    nag_clash = 0
    all_nag = []
    for site, pts in nag_by_site.items():
        all_nag.append(pts)
        nag_min[site] = min_dist_to_points(binder.xyz, pts)
        nag_clash += int((cdist(binder.xyz, pts) < 2.2).sum())
    min_nag = float(min(nag_min.values())) if nag_min else float("nan")
    site_min = {}
    for site in GLY_SITES:
        mask = receptor.res == site
        if np.any(mask):
            site_min[site] = float(d[:, mask].min())
        else:
            site_min[site] = float("nan")

    return {
        "n_severe_clashes_2p2A": n_severe,
        "n_ca_clashes_3p5A": n_ca_clash,
        "min_heavy_dist_A": min_heavy,
        "n_epi16_contacts_4p5A": len(epi_hit),
        "n_epi16_present": len(epi_present),
        "hotspots_hit": hotspots_hit,
        "n_hotspots_present": n_present,
        "V58_hit": hot_hit[58],
        "V58_min_heavy_A": hot_min[58],
        "L80_hit": hot_hit[80],
        "L80_min_heavy_A": hot_min[80],
        "Y139_hit": hot_hit[139],
        "Y139_min_heavy_A": hot_min[139],
        "V58_aro_contacts": v58_aro,
        "L80_aro_contacts": l80_aro,
        "Y139_stack": y139_stack,
        "Y139_cation_pi": y139_cp,
        "b_iface_n": b_n,
        "b_iface_hydro": b_h,
        "b_iface_hydrophilic": b_p,
        "b_iface_pos": b_pos,
        "b_iface_neg": b_neg,
        "b_iface_q": b_q,
        "r_iface_n": r_n,
        "r_iface_hydro": r_h,
        "r_iface_hydrophilic": r_p,
        "r_iface_pos": r_pos,
        "r_iface_neg": r_neg,
        "r_iface_q": r_q,
        "n_salt_bridges_4A": len(salts),
        "n_hb_NO_pairs_3p5A": n_hb,
        "n_hb_res_pairs_3p5A": n_hb_res,
        "n_aromatic_stack": n_stack,
        "n_cation_pi": n_cat,
        "n_charge_attractive_pairs": n_attr,
        "n_charge_repulsive_pairs": n_rep,
        "complementarity_class": comp_class,
        "complementarity_index": comp_index,
        "b46_aa": receptor.aa_of.get(46, ""),
        "b46_direct_contact": int(np.isfinite(b46_min) and b46_min <= 4.5),
        "b46_min_sidechain_A": b46_min,
        "d_ile66_sc_A": d_ile,
        "d_thr66_sc_A": d_thr,
        "b46_identity_sensitive": sensitive,
        "min_nag_heavy_A": min_nag,
        "min_nag_N29_A": nag_min.get(29, float("nan")),
        "min_nag_N45_A": nag_min.get(45, float("nan")),
        "min_nag_N131_A": nag_min.get(131, float("nan")),
        "min_site_N29_A": site_min[29],
        "min_site_N45_A": site_min[45],
        "min_site_N131_A": site_min[131],
        "min_site_N162_A": site_min[162],
        "n_nag_clashes_2p2A": nag_clash,
        "lj_soft_rep": lj_rep,
        "lj_soft_atr": lj_atr,
        "coulomb": coul,
        "hydrophobic_E": hydro_e,
        "surf_phys_total": lj_rep + lj_atr + coul + hydro_e,
        "pyrosetta_status": "skipped_gt_5s_budget",
        "salt_pairs": salt_s,
        "hotspot_aro_pairs": ";".join(aro_notes[:8]),
    }


def transform_bundle_xyz(bundle: Bundle, R, cP, cQ) -> Bundle:
    moved = Bundle.__new__(Bundle)
    # Rebuild via arrays so masks/rings follow the moved coordinates.
    return Bundle(
        apply_rt(bundle.xyz, R, cP, cQ),
        bundle.res.tolist(),
        bundle.aa.tolist(),
        bundle.aname.tolist(),
        bundle.elem.tolist(),
    )


def clash_free(row: dict) -> bool:
    return int(row["n_severe_clashes_2p2A"]) <= 2 and int(row["hotspots_hit"]) >= 2


def summarize(design_id: str, rows: list[dict], meta: dict) -> dict:
    by = {r["conformer"]: r for r in rows}
    n_cf = sum(clash_free(r) for r in rows)
    mean_hot = float(np.mean([r["hotspots_hit"] / 3.0 for r in rows]))
    mean_sev = float(np.mean([r["n_severe_clashes_2p2A"] for r in rows]))
    severe_term = 1.0 - min(1.0, mean_sev / 8.0)
    mean_epi = float(np.mean([
        r["n_epi16_contacts_4p5A"] / max(1, r["n_epi16_present"]) for r in rows
    ]))
    nag_vals = [r["min_nag_heavy_A"] for r in rows if np.isfinite(r["min_nag_heavy_A"])]
    min_nag = float(min(nag_vals)) if nag_vals else float("nan")
    if min_nag >= 8:
        gly = 1.0
    elif min_nag >= 5:
        gly = 0.6
    elif min_nag >= 3.5:
        gly = 0.25
    else:
        gly = 0.0
    salt_q = min(1.0, float(np.mean([r["n_salt_bridges_4A"] for r in rows])) / 3.0)
    ref = by["3DI3_B_WT_I66"]
    alts = [by[n] for n in APO_PEN]
    clash_inc = float(np.mean([max(0, a["n_severe_clashes_2p2A"] - ref["n_severe_clashes_2p2A"]) for a in alts]))
    hot_loss = float(np.mean([max(0, ref["hotspots_hit"] - a["hotspots_hit"]) for a in alts]))
    penalty = clash_inc + hot_loss
    holo_ok = all(clash_free(by[n]) for n in HOLO)
    risk_fail = any(
        by[n]["n_severe_clashes_2p2A"] > 2 or by[n]["hotspots_hit"] == 0
        for n in RISK_SET
    )
    flag = "HIGH_CONFORMER_RISK" if (holo_ok and risk_fail) else "OK"
    n_rescue = 0
    for r in rows:
        epi_pass = (
            r.get("epi_align_status") == "ok"
            and int(r["epi_align_n_severe_clashes_2p2A"]) <= 2
            and int(r["epi_align_hotspots_hit"]) >= 2
        )
        if (not clash_free(r)) and epi_pass:
            n_rescue += 1
    b46_n = sum(int(r["b46_direct_contact"]) for r in rows)
    b46_pen = 6.0 * (b46_n / 9.0)
    score = (
        45.0 * (n_cf / 9.0)
        + 20.0 * mean_hot
        + 15.0 * severe_term
        + 10.0 * mean_epi
        + 5.0 * gly
        + 5.0 * salt_q
        - 10.0 * min(1.0, penalty / 8.0)
        - (15.0 if flag == "HIGH_CONFORMER_RISK" else 0.0)
        - b46_pen
        + min(6.0, 2.0 * n_rescue)
    )
    score = float(np.clip(score, 0.0, 100.0))
    worst = max(rows, key=lambda r: (r["n_severe_clashes_2p2A"], -r["hotspots_hit"]))
    site_vals = []
    for r in rows:
        for key in ("min_site_N29_A", "min_site_N45_A", "min_site_N131_A", "min_site_N162_A"):
            if np.isfinite(r[key]):
                site_vals.append(r[key])
    out = {
        "design_id": design_id,
        "cluster_id": meta.get("cluster_id", ""),
        "route": meta.get("route", ""),
        "length": meta.get("length", meta.get("length_seq", "")),
        "multipdb_compat_score": round(score, 2),
        "n_conformers_clash_free": n_cf,
        "n_conformers_clash_free_frac": round(n_cf / 9.0, 4),
        "holo_vs_apo_penalty": round(penalty, 3),
        "holo_vs_apo_clash_increase": round(clash_inc, 3),
        "holo_vs_apo_hotspot_loss": round(hot_loss, 3),
        "3DI3_overfit_risk_flag": flag,
        "n_epi_align_rescued": n_rescue,
        "mean_severe_clashes": round(mean_sev, 3),
        "max_severe_clashes": int(max(r["n_severe_clashes_2p2A"] for r in rows)),
        "worst_conformer": worst["conformer"],
        "mean_hotspots_hit": round(float(np.mean([r["hotspots_hit"] for r in rows])), 3),
        "ref_hotspots_hit": int(ref["hotspots_hit"]),
        "ref_severe_clashes": int(ref["n_severe_clashes_2p2A"]),
        "ref_epi16_contacts": int(ref["n_epi16_contacts_4p5A"]),
        "ref_min_heavy_A": ref["min_heavy_dist_A"],
        "min_nag_heavy_A": min_nag,
        "min_glycan_site_heavy_A": float(min(site_vals)) if site_vals else float("nan"),
        "n_conformers_b46_contact": b46_n,
        "b46_sensitive_on_ref": int(ref["b46_identity_sensitive"]),
        "ref_d_ile66_A": ref["d_ile66_sc_A"],
        "ref_d_thr66_A": ref["d_thr66_sc_A"],
        "mean_salt_bridges": round(float(np.mean([r["n_salt_bridges_4A"] for r in rows])), 3),
        "mean_hb_pairs": round(float(np.mean([r["n_hb_NO_pairs_3p5A"] for r in rows])), 3),
        "mean_aromatic_stack": round(float(np.mean([r["n_aromatic_stack"] for r in rows])), 3),
        "mean_cation_pi": round(float(np.mean([r["n_cation_pi"] for r in rows])), 3),
        "mean_b_iface_q": round(float(np.mean([r["b_iface_q"] for r in rows])), 3),
        "mean_r_iface_q": round(float(np.mean([r["r_iface_q"] for r in rows])), 3),
        "ref_complementarity": ref["complementarity_class"],
        "ref_lj_soft_rep": ref["lj_soft_rep"],
        "ref_coulomb": ref["coulomb"],
        "ref_hydrophobic_E": ref["hydrophobic_E"],
        "pI": meta.get("pI", ""),
        "net_charge_pH74": meta.get("net_charge_pH74", ""),
        "gravy": meta.get("gravy", ""),
        "max_hydro_run": meta.get("max_hydro_run", ""),
        "dev_monomer_sap_per_res": meta.get("dev_monomer_sap_per_res", ""),
        "dev_surface_hydrophobic_frac": meta.get("dev_surface_hydrophobic_frac", ""),
        "v4_venusg_tm_C": meta.get("v4_venusg_tm_C", ""),
        "v4_venusg_sol": meta.get("v4_venusg_sol", ""),
        "v4_netsolp": meta.get("v4_netsolp", ""),
        "physics_score": meta.get("physics_score", ""),
        "pyr_sc_value": meta.get("pyr_sc_value", ""),
        "pyr_dG": meta.get("pyr_dG", ""),
        "esmfold2_ipsae": meta.get("esmfold2_ipsae", ""),
        "v4_esm_min": meta.get("v4_esm_min", ""),
        "v4_ptx_min": meta.get("v4_ptx_min", ""),
        "v4_btz_min": meta.get("v4_btz_min", ""),
        "v4_chai1_iptm_final": meta.get("v4_chai1_iptm_final", ""),
        "expanded_max_ident_cov80": meta.get("expanded_max_ident_cov80", ""),
        "expanded_closest_source": meta.get("expanded_closest_source", ""),
        "pass_official_70": meta.get("pass_official_70", ""),
        "pass_cross_team_100": meta.get("pass_cross_team_100", ""),
    }
    for name in [s[0] for s in CONFORMER_SPEC]:
        r = by[name]
        out[f"pass_{name}"] = int(clash_free(r))
        out[f"severe_{name}"] = int(r["n_severe_clashes_2p2A"])
        out[f"hot_{name}"] = int(r["hotspots_hit"])
    return out


def _fmt(v, nd=2) -> str:
    if v is None or v == "":
        return "NA"
    try:
        if isinstance(v, str):
            return v
        if not np.isfinite(float(v)):
            return "NA"
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def write_cards(summary: pd.DataFrame, pairs: pd.DataFrame, man_by_cluster: dict) -> None:
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    for idx, cluster in enumerate(PRIORITY, start=1):
        meta = man_by_cluster[cluster]
        did = str(meta["design_id"])
        srow = summary.loc[summary["design_id"] == did].iloc[0]
        sub = pairs.loc[pairs["design_id"] == did].copy()
        order = [c[0] for c in CONFORMER_SPEC]
        sub["_o"] = sub["conformer"].map({n: i for i, n in enumerate(order)})
        sub = sub.sort_values("_o")
        lines = []
        lines.append(f"# 多 PDB 结合卡片 {idx:02d}  簇 {cluster}")
        lines.append("")
        lines.append(f"- design_id: `{did}`")
        lines.append(f"- 路线: {meta.get('route', '')}；长度 {meta.get('length', '')}；簇内通过数 {meta.get('cluster_passing_n', '')}")
        lines.append(f"- 多 PDB 兼容分: **{_fmt(srow['multipdb_compat_score'])}**")
        lines.append(
            f"- 无严重碰撞且 ≥2 热点的构象: **{int(srow['n_conformers_clash_free'])}/9**"
            f"（比例 {_fmt(srow['n_conformers_clash_free_frac'], 3)}）"
        )
        lines.append(
            f"- holo→apo/复合体惩罚: {_fmt(srow['holo_vs_apo_penalty'], 3)}"
            f"（碰撞增幅 {_fmt(srow['holo_vs_apo_clash_increase'], 2)}，热点流失 {_fmt(srow['holo_vs_apo_hotspot_loss'], 2)}）"
        )
        lines.append(f"- 3DI3 构象过拟合标记: **{srow['3DI3_overfit_risk_flag']}**")
        lines.append(f"- 表位对齐挽救的构象数: {int(srow['n_epi_align_rescued'])}")
        lines.append("")
        lines.append("## 四模型分数与已知库原创性")
        lines.append("")
        lines.append("| 指标 | 数值 |")
        lines.append("| --- | --- |")
        for lab, key in (
            ("ESMFold2 ipSAE（单次）", "esmfold2_ipsae"),
            ("v4 ESM min", "v4_esm_min"),
            ("v4 Protenix min", "v4_ptx_min"),
            ("v4 Boltz-2 min", "v4_btz_min"),
            ("v4 Chai-1 ipTM", "v4_chai1_iptm_final"),
            ("物理分", "physics_score"),
            ("PyRosetta shape complementarity", "pyr_sc_value"),
            ("PyRosetta dG", "pyr_dG"),
            ("已知库 max identity（cov≥0.8）", "expanded_max_ident_cov80"),
            ("最近来源", "expanded_closest_source"),
            ("官方 70% 原创通过", "pass_official_70"),
            ("跨团队 100% 通过", "pass_cross_team_100"),
        ):
            lines.append(f"| {lab} | {_fmt(srow[key], 4) if key.startswith('v4_') or key in ('esmfold2_ipsae','physics_score','pyr_sc_value','pyr_dG','expanded_max_ident_cov80') else srow[key]} |")
        lines.append("")
        lines.append("## 单体可开发性（无序列）")
        lines.append("")
        lines.append("| SAP/残基 | 表面疏水比例 | pI | 净电荷 pH7.4 | GRAVY | 最长疏水段 | VenusG Tm (°C) | VenusG 溶解 | NetSolP |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        lines.append(
            f"| {_fmt(srow['dev_monomer_sap_per_res'], 3)} | {_fmt(srow['dev_surface_hydrophobic_frac'], 3)} | "
            f"{_fmt(srow['pI'], 2)} | {_fmt(srow['net_charge_pH74'], 2)} | {_fmt(srow['gravy'], 3)} | "
            f"{srow['max_hydro_run']} | {_fmt(srow['v4_venusg_tm_C'], 2)} | {srow['v4_venusg_sol'] or 'NA'} | {_fmt(srow['v4_netsolp'], 3)} |"
        )
        lines.append("")
        lines.append("暴露疏水斑用表面疏水比例与 SAP/残基表示；单体电荷用整链 pI 与 pH 7.4 净电荷，界面电荷见下表。")
        lines.append("")
        lines.append("## 九个实验构象的核心刚体移植")
        lines.append("")
        lines.append("对齐：ESMFold2 靶点构造号 17–209 的 Cα，去掉环 45–47、77–83、138–141 后叠到该晶体构象，再刚性移植 binder。碰撞是蛋白重原子 < 2.2 Å 的对数。热点命中阈值 4.5 Å。")
        lines.append("")
        lines.append("| 构象 | 严重碰撞 | Cα<3.5 | 最小重原子 | 表位接触/存在 | 热点命中 | V58 | L80 | Y139 | 盐桥 | N/O≤3.5 | 芳香堆积 | 阳离子-π | binder界面电荷 | 受体界面电荷 | 互补 | NAG最近 | B46距离 | B46接触 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['conformer']} | {int(r['n_severe_clashes_2p2A'])} | {int(r['n_ca_clashes_3p5A'])} | "
                f"{_fmt(r['min_heavy_dist_A'])} | {int(r['n_epi16_contacts_4p5A'])}/{int(r['n_epi16_present'])} | "
                f"{int(r['hotspots_hit'])}/{int(r['n_hotspots_present'])} | "
                f"{int(r['V58_hit'])}/{_fmt(r['V58_min_heavy_A'])} | {int(r['L80_hit'])}/{_fmt(r['L80_min_heavy_A'])} | "
                f"{int(r['Y139_hit'])}/{_fmt(r['Y139_min_heavy_A'])} | {int(r['n_salt_bridges_4A'])} | "
                f"{int(r['n_hb_NO_pairs_3p5A'])} | {int(r['n_aromatic_stack'])} | {int(r['n_cation_pi'])} | "
                f"{_fmt(r['b_iface_q'], 1)} | {_fmt(r['r_iface_q'], 1)} | {r['complementarity_class']} | "
                f"{_fmt(r['min_nag_heavy_A'])} | {_fmt(r['b46_min_sidechain_A'])} | {int(r['b46_direct_contact'])} |"
            )
        lines.append("")
        lines.append("## 表位局部对齐（检验环区形变能否被局部叠合吸收）")
        lines.append("")
        lines.append("| 构象 | 状态 | 严重碰撞 | 最小重原子 | 表位接触 | 热点命中 | V58 | L80 | Y139 | 盐桥 | NAG最近 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['conformer']} | {r['epi_align_status']} | {int(r['epi_align_n_severe_clashes_2p2A']) if pd.notna(r['epi_align_n_severe_clashes_2p2A']) else 'NA'} | "
                f"{_fmt(r['epi_align_min_heavy_dist_A'])} | {_fmt(r['epi_align_n_epi16_contacts_4p5A'], 0)} | "
                f"{_fmt(r['epi_align_hotspots_hit'], 0)} | {_fmt(r['epi_align_V58_min_heavy_A'])} | "
                f"{_fmt(r['epi_align_L80_min_heavy_A'])} | {_fmt(r['epi_align_Y139_min_heavy_A'])} | "
                f"{_fmt(r['epi_align_n_salt_bridges_4A'], 0)} | {_fmt(r['epi_align_min_nag_heavy_A'])} |"
            )
        lines.append("")
        lines.append("## 热点、盐桥与芳香接触细节（核心刚体）")
        lines.append("")
        focus = ["3DI3_B_WT_I66", "3DI2_B", "3UP1_A", "3UP1_B", "5J11_B", "7OPB_A", "6P50_C", "6P67_G"]
        for conf in focus:
            r = sub.loc[sub["conformer"] == conf].iloc[0]
            lines.append(
                f"- `{conf}`：V58 {int(r['V58_hit'])} 处 {_fmt(r['V58_min_heavy_A'])} Å"
                f"（芳香环靠近 {int(r['V58_aro_contacts'])}），"
                f"L80 {int(r['L80_hit'])} 处 {_fmt(r['L80_min_heavy_A'])} Å"
                f"（芳香环靠近 {int(r['L80_aro_contacts'])}），"
                f"Y139 {int(r['Y139_hit'])} 处 {_fmt(r['Y139_min_heavy_A'])} Å"
                f"（堆积 {int(r['Y139_stack'])}，阳离子-π {int(r['Y139_cation_pi'])}）。"
                f"盐桥 {int(r['n_salt_bridges_4A'])}：{r['salt_pairs'] or '无'}。"
                f"热点芳香注释：{r['hotspot_aro_pairs'] or '无'}。"
                f"界面组成 binder 疏水/亲水/正/负 "
                f"{int(r['b_iface_hydro'])}/{int(r['b_iface_hydrophilic'])}/{int(r['b_iface_pos'])}/{int(r['b_iface_neg'])}"
                f"（n={int(r['b_iface_n'])}），受体 "
                f"{int(r['r_iface_hydro'])}/{int(r['r_iface_hydrophilic'])}/{int(r['r_iface_pos'])}/{int(r['r_iface_neg'])}"
                f"（n={int(r['r_iface_n'])}）。"
                f"软 LJ 排斥 {_fmt(r['lj_soft_rep'], 1)}，静电 {_fmt(r['coulomb'], 1)}，疏水势 {_fmt(r['hydrophobic_E'], 1)}。"
            )
        lines.append("")
        lines.append("## 糖基化与 B46（Ile66 / Thr66）")
        lines.append("")
        lines.append("糖链坐标来自 3DI3 的真实 NAG（链 C→N131，链 D→N45，链 E→N29；N162 在该晶体中没有建成的 NAG）。NAG 随 3DI3→目标构象的核心刚体变换进入每个构象坐标系。位点距离是 binder 到该构象上 Asn 重原子的最小值。")
        lines.append("")
        lines.append("| 构象 | NAG全体 | N29糖 | N45糖 | N131糖 | N29位点 | N45位点 | N131位点 | N162位点 | 糖碰撞<2.2 | 构象46位 | 自身侧链 | Ile66 | Thr66 | 身份敏感 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['conformer']} | {_fmt(r['min_nag_heavy_A'])} | {_fmt(r['min_nag_N29_A'])} | {_fmt(r['min_nag_N45_A'])} | "
                f"{_fmt(r['min_nag_N131_A'])} | {_fmt(r['min_site_N29_A'])} | {_fmt(r['min_site_N45_A'])} | "
                f"{_fmt(r['min_site_N131_A'])} | {_fmt(r['min_site_N162_A'])} | {int(r['n_nag_clashes_2p2A'])} | "
                f"{r['b46_aa']} | {_fmt(r['b46_min_sidechain_A'])} | {_fmt(r['d_ile66_sc_A'])} | "
                f"{_fmt(r['d_thr66_sc_A'])} | {int(r['b46_identity_sensitive'])} |"
            )
        lines.append("")
        lines.append("参考构象上 Ile66 与 Thr66 侧链距离差用于判断 B46 化学身份是否改变接触；自身侧链距离 ≤ 4.5 Å 记为直接接触。")
        lines.append("")
        lines.append("## 读表约定")
        lines.append("")
        lines.append("6P50 链 C 只覆盖 D1（构造号约 17–109），Tyr139 不在晶体里，热点分母是实际存在的残基。严重碰撞 ≤ 2 且命中 ≥ 2 个核心热点才计入 clash-free。PyRosetta 界面单点超过 5 秒/配对的预算，本表物理项是软 Lennard-Jones、介电 10 的库仑项和疏水接触势，不是 ref2015。")
        lines.append("")
        path = CARD_DIR / f"{idx:02d}_c{cluster}_{did}.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _blank_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace({"": np.nan})


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(4)
    out.to_csv(path, sep="\t", index=False, na_rep="")


def locate_cif(design_id: str, cif_map: dict) -> Path:
    raw = cif_map.get(design_id, "")
    candidates = []
    if raw:
        candidates.append(Path(raw))
    candidates.append(ROOT / "runs/portfolio_nov30/p1_esm_s1/esmfold2/structures" / f"{design_id}.cif")
    candidates.append(ROOT / "runs/portfolio_nov30/p1_esm_s0/esmfold2/structures" / f"{design_id}.cif")
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(design_id)


def main() -> None:
    t0 = time.time()
    construct = read_fasta(CONSTRUCT_FASTA)[0][1]
    if len(construct) != 219:
        raise SystemExit(f"construct length {len(construct)}")
    print(f"[1] construct residues={len(construct)} cpu_only=1", flush=True)

    conformers = {}
    for name, fn, chain, offset in CONFORMER_SPEC:
        path = PDB_DIR / fn
        bundle = parse_pdb_chain(path, chain, offset)
        conformers[name] = {
            "bundle": bundle,
            "ca": bundle.ca_dict(),
            "sc": bundle.sc_xyz,
            "aa_of": bundle.aa_of,
            "pdb_file": fn,
            "chain": chain,
            "offset": offset,
            "resolution": resolution_of(path),
        }
        print(f"    loaded {name} n_heavy={bundle.n} n_ca={len(conformers[name]['ca'])} res46={bundle.aa_of.get(46, '?')}", flush=True)

    nag = parse_nag(PDB_DIR / "3DI3.pdb")
    ile_sc_native = parse_sidechain_only(PDB_DIR / "3DI3_B_WT_I66.pdb", "B", 0, {46}).get(46, {})
    thr_sc_native = parse_sidechain_only(PDB_DIR / "3DI3.pdb", "B", 0, {46}).get(46, {})
    if not ile_sc_native or not thr_sc_native:
        raise SystemExit("missing Ile66 or Thr66 sidechain")
    ile_arr = np.stack(list(ile_sc_native.values()))
    thr_arr = np.stack(list(thr_sc_native.values()))
    print(f"    NAG groups N29={len(nag[29])} N45={len(nag[45])} N131={len(nag[131])} N162_modeled=0", flush=True)

    landscape = build_landscape(conformers, "3DI3_B_WT_I66")
    write_tsv(landscape, OUT_LANDSCAPE)
    by_name = {r["conformer"]: r for _, r in landscape.iterrows()}
    checks = [
        ("3UP1_A_full_core", by_name["3UP1_A"]["rmsd_full_core_ca"], 0.965, 0.02),
        ("3UP1_A_epi16", by_name["3UP1_A"]["rmsd_epi16_ca"], 0.396, 0.02),
        ("3UP1_B_Y139_epi_frame", by_name["3UP1_B"]["ca_dev_epi_frame_Y139"], 3.96, 0.03),
        ("3UP1_B_L80_epi_frame", by_name["3UP1_B"]["ca_dev_epi_frame_L80"], 0.57, 0.03),
        ("3UP1_B_K138_epi_frame", by_name["3UP1_B"]["ca_dev_epi_frame_K138"], 3.10, 0.05),
        ("ref_full_core", by_name["3DI3_B_WT_I66"]["rmsd_full_core_ca"], 0.0, 1e-6),
    ]
    for label, got, want, tol in checks:
        if abs(float(got) - want) > tol:
            raise SystemExit(f"VALIDATION FAIL {label} got={got} want={want}")
        print(f"VALIDATION_OK {label}={float(got):.3f}", flush=True)
    print(f"[1] landscape rows={len(landscape)} -> {OUT_LANDSCAPE}", flush=True)

    man = pd.read_csv(MANIFEST, sep="\t")
    cif_map = dict(zip(man["design_id"].astype(str), man["v4_esm_cif"].fillna("").astype(str)))
    man_by_id = {str(r["design_id"]): r for _, r in man.iterrows()}
    man_by_cluster = {int(r["cluster_id"]): r for _, r in man.iterrows()}
    missing_clusters = [c for c in PRIORITY if c not in man_by_cluster]
    if missing_clusters:
        raise SystemExit(f"missing priority clusters {missing_clusters}")

    fasta_items = read_fasta(FASTA)
    if len(fasta_items) != 53:
        raise SystemExit(f"expected 53 fasta records, got {len(fasta_items)}")

    ref_ca = conformers["3DI3_B_WT_I66"]["ca"]
    pair_rows = []
    t_score = time.time()
    for i, (did, seq) in enumerate(fasta_items, start=1):
        cif = locate_cif(did, cif_map)
        target, binder, n_match = parse_cif(cif, construct)
        t_ca = target.ca_dict()
        meta_row = man_by_id.get(did)
        meta = sequence_numbers(seq)
        if meta_row is not None:
            for col in (
                "cluster_id", "route", "length", "dev_monomer_sap_per_res", "dev_surface_hydrophobic_frac",
                "v4_venusg_tm_C", "v4_venusg_sol", "v4_netsolp", "physics_score", "pyr_sc_value", "pyr_dG",
                "esmfold2_ipsae", "v4_esm_min", "v4_ptx_min", "v4_btz_min", "v4_chai1_iptm_final",
                "expanded_max_ident_cov80", "expanded_closest_source", "pass_official_70", "pass_cross_team_100",
            ):
                val = meta_row[col]
                meta[col] = "" if pd.isna(val) else val
        else:
            meta["cluster_id"] = ""
            meta["route"] = "outsider"
            meta["length"] = len(seq)
        if len(seq) != int(np.sum(binder.is_ca)):
            print(f"WARN length id={did} fasta={len(seq)} cif_ca={int(np.sum(binder.is_ca))}", flush=True)
        for name, _fn, _ch, _off in CONFORMER_SPEC:
            rec = conformers[name]
            mob_ca = rec["ca"]
            rigid = shared_span(t_ca, mob_ca, LOOP_SET)
            epi_keys = [k for k in EPI if k in t_ca and k in mob_ca]
            crystal_rigid = shared_span(ref_ca, mob_ca, LOOP_SET)
            _rms_c, Rc, cPc, cQc = fit_rmsd(ref_ca, mob_ca, crystal_rigid)
            nag_here = {s: apply_rt(pts, Rc, cPc, cQc) for s, pts in nag.items()}
            ile_here = apply_rt(ile_arr, Rc, cPc, cQc)
            thr_here = apply_rt(thr_arr, Rc, cPc, cQc)
            row = {
                "design_id": did,
                "cluster_id": meta.get("cluster_id", ""),
                "conformer": name,
                "align_primary": "rigid_core_ca",
                "n_target_match": n_match,
                "cif_name": cif.name,
            }
            if len(rigid) < 20:
                row["epi_align_status"] = "insufficient_core"
                pair_rows.append(row)
                continue
            _rms, R, cP, cQ = fit_rmsd(t_ca, mob_ca, rigid)
            moved = transform_bundle_xyz(binder, R, cP, cQ)
            core_metrics = score_pose(moved, rec["bundle"], nag_here, ile_here, thr_here)
            row.update(core_metrics)
            if len(epi_keys) < 8:
                row["epi_align_status"] = "insufficient_epitope"
                for k in (
                    "epi_align_n_severe_clashes_2p2A", "epi_align_n_ca_clashes_3p5A", "epi_align_min_heavy_dist_A",
                    "epi_align_n_epi16_contacts_4p5A", "epi_align_hotspots_hit", "epi_align_V58_min_heavy_A",
                    "epi_align_L80_min_heavy_A", "epi_align_Y139_min_heavy_A", "epi_align_n_salt_bridges_4A",
                    "epi_align_min_nag_heavy_A",
                ):
                    row[k] = np.nan
            else:
                _rms_e, Re, cPe, cQe = fit_rmsd(t_ca, mob_ca, epi_keys)
                moved_e = transform_bundle_xyz(binder, Re, cPe, cQe)
                epi_metrics = score_pose(moved_e, rec["bundle"], nag_here, ile_here, thr_here)
                row["epi_align_status"] = "ok"
                row["epi_align_n_severe_clashes_2p2A"] = epi_metrics["n_severe_clashes_2p2A"]
                row["epi_align_n_ca_clashes_3p5A"] = epi_metrics["n_ca_clashes_3p5A"]
                row["epi_align_min_heavy_dist_A"] = epi_metrics["min_heavy_dist_A"]
                row["epi_align_n_epi16_contacts_4p5A"] = epi_metrics["n_epi16_contacts_4p5A"]
                row["epi_align_hotspots_hit"] = epi_metrics["hotspots_hit"]
                row["epi_align_V58_min_heavy_A"] = epi_metrics["V58_min_heavy_A"]
                row["epi_align_L80_min_heavy_A"] = epi_metrics["L80_min_heavy_A"]
                row["epi_align_Y139_min_heavy_A"] = epi_metrics["Y139_min_heavy_A"]
                row["epi_align_n_salt_bridges_4A"] = epi_metrics["n_salt_bridges_4A"]
                row["epi_align_min_nag_heavy_A"] = epi_metrics["min_nag_heavy_A"]
            pair_rows.append(row)
        if i == 1 or i % 10 == 0 or i == len(fasta_items):
            elapsed = time.time() - t_score
            print(f"[2] scored {i}/{len(fasta_items)} pairs={len(pair_rows)} elapsed_s={elapsed:.1f}", flush=True)
        # Drop the sequence object before the next iteration keeps only numbers.
        del seq

    pairs = pd.DataFrame(pair_rows)
    if len(pairs) != 53 * 9:
        raise SystemExit(f"pair rows {len(pairs)} != 477")
    write_tsv(pairs, OUT_PAIRS)
    print(f"[2] pairs={len(pairs)} -> {OUT_PAIRS} score_s={time.time() - t_score:.1f}", flush=True)

    summaries = []
    for did, _seq in fasta_items:
        rows = pairs.loc[pairs["design_id"] == did].to_dict("records")
        meta = sequence_numbers(_seq) if False else {}
        # meta already stored only via summary rebuild from the pair rows + manifest
        meta_row = man_by_id.get(did)
        # Recover sequence numbers from the already-computed summary fields by recomputing
        # inside this loop from fasta again would reprint risk. Recompute privately.
        meta = {}
        del _seq
    # Second pass uses stored numbers only: rebuild meta from fasta without logging it.
    fasta_metrics = {}
    for did, seq in fasta_items:
        fasta_metrics[did] = sequence_numbers(seq)
        del seq
    for did, _ in fasta_items:
        meta = dict(fasta_metrics[did])
        meta_row = man_by_id.get(did)
        if meta_row is not None:
            for col in (
                "cluster_id", "route", "length", "dev_monomer_sap_per_res", "dev_surface_hydrophobic_frac",
                "v4_venusg_tm_C", "v4_venusg_sol", "v4_netsolp", "physics_score", "pyr_sc_value", "pyr_dG",
                "esmfold2_ipsae", "v4_esm_min", "v4_ptx_min", "v4_btz_min", "v4_chai1_iptm_final",
                "expanded_max_ident_cov80", "expanded_closest_source", "pass_official_70", "pass_cross_team_100",
            ):
                val = meta_row[col]
                meta[col] = "" if pd.isna(val) else val
        else:
            meta["cluster_id"] = ""
            meta["route"] = "outsider"
            meta["length"] = meta["length_seq"]
        rows = pairs.loc[pairs["design_id"] == did].to_dict("records")
        summaries.append(summarize(did, rows, meta))
    summary = pd.DataFrame(summaries).sort_values(
        ["multipdb_compat_score", "n_conformers_clash_free"], ascending=[False, False]
    )
    write_tsv(summary, OUT_SUMMARY)
    write_cards(summary, pairs, man_by_cluster)
    n_high = int((summary["3DI3_overfit_risk_flag"] == "HIGH_CONFORMER_RISK").sum())
    print(f"[3] cards={len(list(CARD_DIR.glob('*.md')))} summary={OUT_SUMMARY}", flush=True)
    print(
        f"STATS n={len(summary)} high_risk={n_high} "
        f"score_max={summary['multipdb_compat_score'].max():.2f} "
        f"score_min={summary['multipdb_compat_score'].min():.2f} "
        f"score_median={summary['multipdb_compat_score'].median():.2f} "
        f"mean_clash_free={summary['n_conformers_clash_free'].mean():.2f}",
        flush=True,
    )
    top = summary.head(5)[["design_id", "cluster_id", "multipdb_compat_score", "n_conformers_clash_free", "3DI3_overfit_risk_flag"]]
    bot = summary.tail(5)[["design_id", "cluster_id", "multipdb_compat_score", "n_conformers_clash_free", "3DI3_overfit_risk_flag"]]
    print("TOP5", flush=True)
    print(top.to_string(index=False), flush=True)
    print("BOTTOM5", flush=True)
    print(bot.to_string(index=False), flush=True)
    ref_pairs = pairs.loc[pairs["conformer"] == "3DI3_B_WT_I66"]
    print(
        f"REF_POSE median_severe={ref_pairs['n_severe_clashes_2p2A'].median():.1f} "
        f"median_hot={ref_pairs['hotspots_hit'].median():.1f} "
        f"median_epi={ref_pairs['n_epi16_contacts_4p5A'].median():.1f} "
        f"median_nag={ref_pairs['min_nag_heavy_A'].median():.2f} "
        f"median_min_heavy={ref_pairs['min_heavy_dist_A'].median():.2f}",
        flush=True,
    )
    print(f"DONE_SCORE elapsed_s={time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
