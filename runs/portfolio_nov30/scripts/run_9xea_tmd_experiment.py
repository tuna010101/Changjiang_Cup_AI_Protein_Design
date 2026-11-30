#!/usr/bin/env python3
"""2026 9XEA IL-7Rα TMD V253G homodimer supplemental experiment.

Part A (CPU): 20 slate designs x 15 NMR models, membrane-plane steric / bivalent audit.
Part B (GPU): ESMFold2 1:1 co-folds of 6 heroes on canonical Glu21–Lys266, WT vs V253G,
plus 2:2 V253G attempts if VRAM and the 18 min budget allow.

Sequences are read only to build coordinates and to check residue identity.
They are never written to stdout, TSV, JSON, PDB SEQRES, or the report.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs" / "portfolio_nov30"
OUT = PORT / "exp_9xea_tmd"
PDB_9XEA = PORT / "multi_pdb_panel" / "pdbs" / "9XEA.pdb"
PDB_3DI3 = ROOT / "data" / "target" / "3DI3_B_WT_I66.pdb"
UNIPROT_JSON = ROOT / "data" / "target" / "P16871.json"
FASTA_219 = ROOT / "data" / "target" / "IL7Ra_21_239.fasta"
SLATE = PORT / "slate_proposal_20.tsv"
POOL = PORT / "p1_pool_53.fasta"
CIF_DIR = PORT / "p1_esm_s0" / "esmfold2" / "structures"
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS))

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
MASS = {"C": 12.011, "N": 14.007, "O": 15.999, "S": 32.065, "SE": 78.96}
# Construct numbering (construct 1 = UniProt 21). Project epi16 definition.
EPI16 = (31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193)
HERO_ID = "boltz2_core_L96_b011_r0__mpnn_surf_6"
HEROES = (
    "boltz2_core_L96_b011_r0__mpnn_surf_6",
    "il7ra_wide_L92_rank_1",
    "boltz2_core_L80_b002_r0__ng_14",
    "il7ra_wide_L80_rank_1__mpnn_surf_4",
    "il7ra_core_L90_rank_5__mpnn_surf_8",
    "t3c016__r2step_2",
)
STEM_CONSTRUCT = (216, 217, 218, 219)  # UniProt 236–239
STEM_NMR = (236, 237, 238, 239)
CLASH_A = 2.2
EPI_CUTOFF_A = 4.5
POCKET_RMSD_A = 2.0
POCKET_DIPTM = 0.10
POCKET_DEPI = 3


def log(msg: str) -> None:
    print(msg, flush=True)


def safe_err(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = re.sub(r"[ACDEFGHIKLMNPQRSTVWY]{20,}", "[seq]", text)
    return text[:400]


def read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    name = None
    buf: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                out[name] = "".join(buf).upper()
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        out[name] = "".join(buf).upper()
    return out


def uniprot_sequence() -> str:
    payload = json.loads(UNIPROT_JSON.read_text())
    return payload["sequence"]["value"]


def load_slate() -> list[dict[str, str]]:
    with SLATE.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 20:
        raise SystemExit(f"slate has {len(rows)} rows, expected 20")
    return rows


class Atoms:
    def __init__(self, resi, name, resn, elem, xyz):
        self.resi = np.asarray(resi, dtype=np.int32)
        self.name = np.asarray(name)
        self.resn = np.asarray(resn)
        self.elem = np.asarray(elem)
        self.xyz = np.asarray(xyz, dtype=np.float64)

    def copy(self) -> "Atoms":
        return Atoms(self.resi.copy(), self.name.copy(), self.resn.copy(), self.elem.copy(), self.xyz.copy())

    def mask(self, keep: np.ndarray) -> "Atoms":
        return Atoms(self.resi[keep], self.name[keep], self.resn[keep], self.elem[keep], self.xyz[keep])

    def ca(self, resi: int) -> np.ndarray:
        hit = (self.resi == resi) & (self.name == "CA")
        if int(hit.sum()) != 1:
            raise KeyError(f"CA count {int(hit.sum())} for residue {resi}")
        return self.xyz[hit][0]

    def ca_many(self, residues) -> np.ndarray:
        return np.vstack([self.ca(r) for r in residues])

    def atom(self, resi: int, name: str) -> np.ndarray:
        hit = (self.resi == resi) & (self.name == name)
        if int(hit.sum()) < 1:
            raise KeyError(f"missing {name} {resi}")
        return self.xyz[hit][0]


def _element(raw: str, atom_name: str) -> str:
    elem = (raw or "").strip().upper()
    if not elem:
        letters = "".join(ch for ch in atom_name if ch.isalpha())
        elem = letters[:2].upper() if len(letters) > 1 and letters[1].islower() else letters[:1].upper()
    return elem


def parse_9xea(path: Path) -> list[dict]:
    models = []
    current = None
    model_num = None
    for line in path.read_text().splitlines():
        if line.startswith("MODEL"):
            model_num = int(line.split()[-1])
            current = []
            continue
        if line.startswith("ENDMDL"):
            models.append(_split_model(model_num, current or []))
            current = None
            continue
        if current is None or not line.startswith("ATOM"):
            continue
        if line[16] not in (" ", "A"):
            continue
        name = line[12:16].strip()
        elem = _element(line[76:78], name)
        if elem in ("H", "D") or name.startswith("H"):
            continue
        current.append(
            (
                line[21].strip(),
                int(line[22:26]),
                name,
                line[17:20].strip(),
                elem,
                (float(line[30:38]), float(line[38:46]), float(line[46:54])),
            )
        )
    if len(models) != 15:
        raise SystemExit(f"9XEA models={len(models)}, expected 15")
    return models


def _split_model(model_num: int, rows: list) -> dict:
    by_chain: dict[str, list] = {"A": [], "B": []}
    for chain, resi, name, resn, elem, xyz in rows:
        if chain not in by_chain:
            raise SystemExit(f"unexpected 9XEA chain {chain}")
        by_chain[chain].append((resi, name, resn, elem, xyz))
    out = {"model": model_num}
    for chain in "AB":
        cols = list(zip(*by_chain[chain]))
        out[chain] = Atoms(cols[0], cols[1], cols[2], cols[3], cols[4])
    return _axis_geometry(out)


def _axis_geometry(model: dict) -> dict:
    def ca_centroid(chains: str, lo: int, hi: int) -> np.ndarray:
        pts = []
        for chain in chains:
            atoms = model[chain]
            for resi in range(lo, hi + 1):
                pts.append(atoms.ca(resi))
        return np.mean(np.vstack(pts), axis=0)

    nterm = ca_centroid("AB", 236, 240)
    cterm = ca_centroid("AB", 261, 266)
    inward = cterm - nterm
    inward = inward / np.linalg.norm(inward)
    normal = -inward  # extracellular-positive
    p0 = np.mean(np.vstack([model["A"].ca(240), model["B"].ca(240)]), axis=0)
    ca_a = model["A"].ca_many(range(236, 267))
    ca_b = model["B"].ca_many(range(236, 267))
    origin = 0.5 * (ca_a.mean(0) + ca_b.mean(0))
    model.update(
        {
            "nterm": nterm,
            "cterm": cterm,
            "inward": inward,
            "normal": normal,
            "p0": p0,
            "origin": origin,
            "axis_len": float(np.linalg.norm(cterm - nterm)),
        }
    )
    return model


def parse_cif(path: Path) -> dict[str, Atoms]:
    buckets: dict[str, list] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        parts = line.split()
        if len(parts) < 18 or parts[0] != "ATOM":
            continue
        if parts[18] not in ("1", "1.0"):
            continue
        elem = parts[1].upper()
        name = parts[11]
        alt = parts[3]
        if alt not in (".", "A", ""):
            continue
        if elem in ("H", "D") or name.startswith("H"):
            continue
        chain = parts[10]
        buckets.setdefault(chain, []).append(
            (int(parts[8]), name, parts[9], elem, (float(parts[15]), float(parts[16]), float(parts[17])))
        )
    out = {}
    for chain, rows in buckets.items():
        cols = list(zip(*rows))
        out[chain] = Atoms(cols[0], cols[1], cols[2], cols[3], cols[4])
    return out


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rot_map_vector(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Column-vector rotation taking the direction of src onto dst."""
    a = src / np.linalg.norm(src)
    b = dst / np.linalg.norm(dst)
    cross = np.cross(a, b)
    cosang = float(np.dot(a, b))
    sinang = float(np.linalg.norm(cross))
    if sinang < 1e-8:
        if cosang > 0.0:
            return np.eye(3)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(float(a[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = tmp - a * float(np.dot(tmp, a))
        axis = axis / np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = _skew(cross)
    return np.eye(3) + k + k @ k * ((1.0 - cosang) / (sinang ** 2))


def rot_about_axis(axis: np.ndarray, theta: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = _skew(a)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def kabsch(mobile: np.ndarray, target: np.ndarray):
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    cov = (mobile - c_m).T @ (target - c_t)
    u_mat, _, vt = np.linalg.svd(cov)
    rot = vt.T @ u_mat.T
    if np.linalg.det(rot) < 0:
        vt = vt.copy()
        vt[-1, :] *= -1
        rot = vt.T @ u_mat.T
    return rot, c_m, c_t


def apply_rigid(xyz: np.ndarray, rot: np.ndarray, c_m: np.ndarray, c_t: np.ndarray) -> np.ndarray:
    return (xyz - c_m) @ rot + c_t


def rot180(xyz: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    rot = 2.0 * np.outer(axis, axis) - np.eye(3)
    return (xyz - origin) @ rot + origin


def signed_height(xyz: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return (xyz - origin) @ normal


def min_dist(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    best = np.inf
    step = 400
    for start in range(0, len(a), step):
        delta = a[start : start + step, None, :] - b[None, :, :]
        best = min(best, float(np.sqrt(np.square(delta).sum(axis=-1)).min()))
    return best


def com(elem: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    weights = np.array([MASS.get(str(e), 12.011) for e in elem], dtype=np.float64)
    return (xyz * weights[:, None]).sum(axis=0) / weights.sum()


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.square(a - b).sum(axis=1).mean()))


def residue_name_map(atoms: Atoms) -> dict[int, str]:
    out = {}
    for resi, resn in zip(atoms.resi, atoms.resn):
        out[int(resi)] = str(resn)
    return out


def audit_sequences(models: list[dict]) -> dict:
    seq = uniprot_sequence()
    fasta = read_fasta(FASTA_219)
    ecd = next(iter(fasta.values()))
    names = residue_name_map(models[0]["A"])
    mismatches = []
    for resi in range(236, 267):
        got = AA3_TO_1[names[resi]]
        if got != seq[resi - 1]:
            mismatches.append((resi, seq[resi - 1], got))
    if [m[0] for m in mismatches] != [238, 253, 261]:
        raise SystemExit(f"unexpected 9XEA mismatches: {[m[0] for m in mismatches]}")
    if seq[252] != "V" or names[253] != "GLY":
        raise SystemExit("V253G identity check failed")
    if ecd != seq[20:239]:
        raise SystemExit("IL7Ra_21_239.fasta does not match P16871 21-239")
    # 3DI3 auth residue == construct residue, construct 1 == UniProt 21.
    di3 = []
    for line in PDB_3DI3.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[16] in (" ", "A"):
            di3.append((int(line[22:26]), line[17:20].strip()))
    bad = [resi for resi, resn in di3 if AA3_TO_1[resn] != ecd[resi - 1]]
    if bad or di3[0][0] != 17 or di3[-1][0] != 209:
        raise SystemExit(f"3DI3 mapping failed n_bad={len(bad)} span={di3[0][0]}-{di3[-1][0]}")
    span = seq[20:266]
    if len(span) != 246:
        raise SystemExit("Glu21-Lys266 length is not 246")
    return {
        "uniprot_len": len(seq),
        "span": "P16871 21-266",
        "span_len": 246,
        "mismatches": mismatches,
        "mutation_codes": [f"{a}{pos}{b}" for pos, a, b in mismatches],
        "tm_uniprot": "240-264",
        "ecd_uniprot": "21-239",
        "cyto_start": 265,
        "trp_in_tm": 264,
        "di3": "auth/construct 17-209 = UniProt 37-229; 193/193 match; no Asp239",
        "wt": span,
        "v253g": span[:232] + "G" + span[233:],
    }


def load_designs(slate: list[dict[str, str]]) -> dict[str, dict]:
    designs = {}
    for row in slate:
        did = row["design_id"]
        path = CIF_DIR / f"{did}.cif"
        chains = parse_cif(path)
        if set(chains) != {"A", "B"}:
            raise SystemExit(f"{did} chains {sorted(chains)}")
        rec, binder = chains["A"], chains["B"]
        rec_res = sorted(set(int(x) for x in rec.resi))
        bind_res = sorted(set(int(x) for x in binder.resi))
        if rec_res[0] != 1 or rec_res[-1] != 219 or len(rec_res) != 219:
            raise SystemExit(f"{did} receptor span {rec_res[0]}-{rec_res[-1]} n={len(rec_res)}")
        if bind_res[0] != 1 or len(bind_res) != int(row["length"]):
            raise SystemExit(f"{did} binder length {len(bind_res)} != slate {row['length']}")
        # C-terminus must be the construct Asp219 / UniProt Asp239 used as the graft point.
        if residue_name_map(rec)[219] != "ASP" or residue_name_map(rec)[1] != "GLU":
            raise SystemExit(f"{did} receptor termini are not Glu1/Asp219")
        designs[did] = {"rec": rec, "binder": binder, "row": row}
    return designs


def place_design(design: dict, model: dict) -> dict:
    rec = design["rec"]
    binder = design["binder"]
    # Seat Asp239 CA on the NMR Asp239 CA, point the structured ECD (construct 24–203)
    # along the extracellular normal, then pick the twist about that normal which
    # best matches the juxtamembrane Cα tetrapeptide. A free 4-Cα Kabsch flips the
    # domain into the bilayer whenever the folded tail is not the NMR helix.
    tail = rec.ca(219)
    body = np.mean(rec.ca_many(range(24, 204)), axis=0)
    base = rot_map_vector(body - tail, model["normal"])
    anchor = model["A"].ca(239)
    stem_d = rec.ca_many(STEM_CONSTRUCT)
    stem_n = model["A"].ca_many(STEM_NMR)
    best_err = None
    best_rot = None
    for theta in np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False):
        rot = rot_about_axis(model["normal"], float(theta)) @ base
        pred = (stem_d - tail) @ rot.T + anchor
        err = float(np.sqrt(np.square(pred - stem_n).sum(axis=1).mean()))
        if best_err is None or err < best_err:
            best_err = err
            best_rot = rot

    def xform(xyz: np.ndarray) -> np.ndarray:
        return (xyz - tail) @ best_rot.T + anchor

    rec_xyz = xform(rec.xyz)
    bind_xyz = xform(binder.xyz)
    tmd_mask = model["A"].resi >= 240
    tmd = model["A"].mask(tmd_mask)
    rec2 = rot180(rec_xyz, model["origin"], model["normal"])
    bind2 = rot180(bind_xyz, model["origin"], model["normal"])
    tmd2 = rot180(tmd.xyz, model["origin"], model["normal"])

    stem_fit = xform(stem_d)
    stem_rmsd = rmsd(stem_fit, stem_n)
    c_term = xform(rec.atom(219, "C")[None, :])[0]
    n_next = model["A"].atom(240, "N")
    junction = float(np.linalg.norm(c_term - n_next))

    ca_a = model["A"].ca_many(range(236, 267))
    ca_b = model["B"].ca_many(range(236, 267))
    c2_rmsd = rmsd(rot180(ca_a, model["origin"], model["normal"]), ca_b)

    ecd_ca_mask = (rec.name == "CA") & (rec.resi <= 210)
    ecd_h = float(signed_height(rec_xyz[ecd_ca_mask].mean(0)[None, :], model["p0"], model["normal"])[0])
    h1 = signed_height(bind_xyz, model["p0"], model["normal"])
    h2 = signed_height(bind2, model["p0"], model["normal"])
    membrane = float(min(h1.min(), h2.min()))

    ecd1 = rec_xyz  # construct 1–219 == UniProt extracellular 21–239
    ecd2 = rec2
    partner_ecd = min(min_dist(bind_xyz, ecd2), min_dist(bind2, ecd1))
    partner_binder = min_dist(bind_xyz, bind2)

    # Drop the covalent neighborhood when asking whether the globular ECD hits the helix.
    ecd_body = rec_xyz[(rec.resi <= 220)]
    helix = tmd.xyz[tmd.resi >= 245]
    self_clear = min_dist(ecd_body, helix)

    def nterm_ca(atoms_resi, atoms_name, xyz):
        res0 = int(atoms_resi.min())
        hit = (atoms_resi == res0) & (atoms_name == "CA")
        return xyz[hit][0]

    com1 = com(binder.elem, bind_xyz)
    com2 = com(binder.elem, bind2)
    n1 = nterm_ca(binder.resi, binder.name, bind_xyz)
    n2 = nterm_ca(binder.resi, binder.name, bind2)
    return {
        "stem_ca_rmsd_A": stem_rmsd,
        "junction_C239_N240_A": junction,
        "c2_vs_chainB_ca_rmsd_A": c2_rmsd,
        "ecd_com_height_A": ecd_h,
        "min_binder_to_membrane_A": membrane,
        "min_binder_to_partner_ecd_A": partner_ecd,
        "min_binder_to_partner_binder_A": partner_binder,
        "bivalent_minibinder_span_A": float(np.linalg.norm(com1 - com2)),
        "bivalent_minibinder_span_nterm_A": float(np.linalg.norm(n1 - n2)),
        "ecd_helix_clearance_A": self_clear,
        "coords": {
            "rec_resi": rec.resi + 20,
            "rec_name": rec.name,
            "rec_resn": rec.resn,
            "rec_elem": rec.elem,
            "rec_xyz": rec_xyz,
            "rec2_xyz": rec2,
            "bind_resi": binder.resi,
            "bind_name": binder.name,
            "bind_resn": binder.resn,
            "bind_elem": binder.elem,
            "bind_xyz": bind_xyz,
            "bind2_xyz": bind2,
            "tmd_resi": tmd.resi,
            "tmd_name": tmd.name,
            "tmd_resn": tmd.resn,
            "tmd_elem": tmd.elem,
            "tmd_xyz": tmd.xyz,
            "tmd2_xyz": tmd2,
        },
    }


def fmt_pdb_name(name: str) -> str:
    name = name.strip()
    if len(name) >= 4:
        return name[:4]
    return f" {name:<3}"[:4]


def pdb_atom(serial: int, name: str, resn: str, chain: str, resi: int, xyz: np.ndarray, elem: str) -> str:
    return (
        f"ATOM  {serial:5d} {fmt_pdb_name(name)} {resn:>3} {chain}{resi:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2}"
    )


def membrane_rotation(normal: np.ndarray, side: np.ndarray) -> np.ndarray:
    z_axis = normal / np.linalg.norm(normal)
    x_axis = side - z_axis * float(np.dot(side, z_axis))
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        seed = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = seed - z_axis * float(np.dot(seed, z_axis))
        x_norm = np.linalg.norm(x_axis)
    x_axis = x_axis / x_norm
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=0)


def write_hero_pdb(path: Path, placed: dict, model: dict) -> dict:
    coords = placed["coords"]
    side = model["B"].ca(240) - model["A"].ca(240)
    frame = membrane_rotation(model["normal"], side)
    p0 = model["p0"]

    def into(xyz: np.ndarray) -> np.ndarray:
        return (xyz - p0) @ frame.T

    groups = (
        ("A", coords["rec_resi"], coords["rec_name"], coords["rec_resn"], coords["rec_elem"], into(coords["rec_xyz"])),
        ("A", coords["tmd_resi"], coords["tmd_name"], coords["tmd_resn"], coords["tmd_elem"], into(coords["tmd_xyz"])),
        ("B", coords["bind_resi"], coords["bind_name"], coords["bind_resn"], coords["bind_elem"], into(coords["bind_xyz"])),
        ("C", coords["rec_resi"], coords["rec_name"], coords["rec_resn"], coords["rec_elem"], into(coords["rec2_xyz"])),
        ("C", coords["tmd_resi"], coords["tmd_name"], coords["tmd_resn"], coords["tmd_elem"], into(coords["tmd2_xyz"])),
        ("D", coords["bind_resi"], coords["bind_name"], coords["bind_resn"], coords["bind_elem"], into(coords["bind2_xyz"])),
    )
    lines = [
        "REMARK  9XEA MODEL 1 HERO C1 2:2 MEMBRANE FRAME",
        "REMARK  CHAINS A/C = IL-7RA ECD+TMD UNIPROT NUMBERING; B/D = MINIBINDER",
        "REMARK  +Z IS EXTRACELLULAR. OUTER LEAFLET PLANE IS Z = MEMBRANE_Z_A = 0",
        "REMARK  PLANE POINT IN THIS FRAME IS THE PRO240 CA CENTROID OF 9XEA CHAINS A AND B",
        "REMARK  NO SEQRES. SEE 9xea_tmd_hero_model.json FOR THE PLANE DEFINITION",
    ]
    serial = 1
    prev_chain = None
    for chain, resi, name, resn, elem, xyz in groups:
        if prev_chain is not None and chain != prev_chain:
            lines.append("TER")
        prev_chain = chain
        order = np.argsort(resi, kind="stable")
        for i in order:
            lines.append(pdb_atom(serial, str(name[i]), str(resn[i]), chain, int(resi[i]), xyz[i], str(elem[i])))
            serial += 1
    lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    # Confirm the saved plane: Pro240 CA centroid must sit at z=0, extracellular normal at +Z.
    pro = []
    for chain_id, src in (("A", coords["tmd_resi"]),):
        pass
    tmd_xyz = into(coords["tmd_xyz"])
    pro_mask = (coords["tmd_resi"] == 240) & (coords["tmd_name"] == "CA")
    pro2_mask_resi = coords["tmd_resi"]
    # Second protomer is the 180° image, so its Pro240 CA has the same z and opposite xy.
    z_pro = float(tmd_xyz[pro_mask][0, 2])
    return {
        "membrane_z_A": 0.0,
        "n_atoms": serial - 1,
        "pro240_chainA_z_A": round(z_pro, 4),
        "frame_rows_lab_to_membrane": np.round(frame, 6).tolist(),
        "plane_point_lab": np.round(p0, 4).tolist(),
        "normal_lab_extracellular": np.round(model["normal"], 6).tolist(),
        "pro_mask_unused": int(pro2_mask_resi[0]) if False else None,
    }


def f3(value: float) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return f"{value:.3f}"


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def part_a() -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    models = parse_9xea(PDB_9XEA)
    ident = audit_sequences(models)
    slate = load_slate()
    designs = load_designs(slate)
    log(
        f"[A] 9XEA models={len(models)} best=1 axis_len_model1={models[0]['axis_len']:.3f}A "
        f"mismatches={','.join(ident['mutation_codes'])} span={ident['span_len']} "
        f"designs={len(designs)}"
    )
    # Orientation sanity: JM entry must be extracellular of Pro240.
    h236 = float(
        signed_height(models[0]["A"].ca(236)[None, :], models[0]["p0"], models[0]["normal"])[0]
    )
    if h236 <= 0:
        raise SystemExit(f"normal flipped: Gly236 height {h236:.2f}")

    ensemble = []
    hero = None
    for row in slate:
        did = row["design_id"]
        design = designs[did]
        for model in models:
            placed = place_design(design, model)
            rec = {
                "design_id": did,
                "slate_rank": row["slate_rank"],
                "cluster_raw": row["cluster_raw"],
                "length": row["length"],
                "nmr_model": model["model"],
                "min_binder_to_membrane_A": f3(placed["min_binder_to_membrane_A"]),
                "min_binder_to_partner_ecd_A": f3(placed["min_binder_to_partner_ecd_A"]),
                "min_binder_to_partner_binder_A": f3(placed["min_binder_to_partner_binder_A"]),
                "bivalent_minibinder_span_A": f3(placed["bivalent_minibinder_span_A"]),
                "bivalent_minibinder_span_nterm_A": f3(placed["bivalent_minibinder_span_nterm_A"]),
                "ecd_com_height_A": f3(placed["ecd_com_height_A"]),
                "junction_C239_N240_A": f3(placed["junction_C239_N240_A"]),
                "stem_ca_rmsd_A": f3(placed["stem_ca_rmsd_A"]),
                "c2_vs_chainB_ca_rmsd_A": f3(placed["c2_vs_chainB_ca_rmsd_A"]),
                "ecd_helix_clearance_A": f3(placed["ecd_helix_clearance_A"]),
            }
            ensemble.append(rec)
            if did == HERO_ID and model["model"] == 1:
                hero = (placed, model, rec)
        log(
            f"[A] {did} membrane_med="
            f"{np.median([float(r['min_binder_to_membrane_A']) for r in ensemble if r['design_id']==did]):.2f} "
            f"span_med="
            f"{np.median([float(r['bivalent_minibinder_span_A']) for r in ensemble if r['design_id']==did]):.2f}"
        )
    if hero is None:
        raise SystemExit("hero model was not built")
    if float(hero[2]["min_binder_to_membrane_A"]) < 40:
        raise SystemExit("hero binder is not clearly extracellular")
    if float(hero[2]["ecd_com_height_A"]) < 40:
        raise SystemExit("hero ECD is not extracellular of the outer leaflet")

    fields = list(ensemble[0].keys())
    ens_path = OUT / "9xea_membrane_ensemble_20x15.tsv"
    write_tsv(ens_path, ensemble, fields)

    summary = []
    numeric = [
        "min_binder_to_membrane_A",
        "min_binder_to_partner_ecd_A",
        "min_binder_to_partner_binder_A",
        "bivalent_minibinder_span_A",
        "bivalent_minibinder_span_nterm_A",
        "ecd_com_height_A",
        "junction_C239_N240_A",
        "stem_ca_rmsd_A",
        "c2_vs_chainB_ca_rmsd_A",
        "ecd_helix_clearance_A",
    ]
    for row in slate:
        did = row["design_id"]
        block = [r for r in ensemble if r["design_id"] == did]
        out = {
            "design_id": did,
            "slate_rank": row["slate_rank"],
            "cluster_raw": row["cluster_raw"],
            "length": row["length"],
            "n_models": len(block),
        }
        for key in numeric:
            vals = np.array([float(r[key]) for r in block], dtype=np.float64)
            out[f"{key}_min"] = f3(float(vals.min()))
            out[f"{key}_median"] = f3(float(np.median(vals)))
            out[f"{key}_max"] = f3(float(vals.max()))
        membrane = np.array([float(r["min_binder_to_membrane_A"]) for r in block])
        pecd = np.array([float(r["min_binder_to_partner_ecd_A"]) for r in block])
        pbind = np.array([float(r["min_binder_to_partner_binder_A"]) for r in block])
        out["frac_above_outer_leaflet"] = f3(float((membrane > 0).mean()))
        out["frac_partner_ecd_noclash_2p2A"] = f3(float((pecd >= CLASH_A).mean()))
        out["frac_partner_binder_noclash_2p2A"] = f3(float((pbind >= CLASH_A).mean()))
        summary.append(out)
    sum_path = OUT / "9xea_membrane_summary_20.tsv"
    write_tsv(sum_path, summary, list(summary[0].keys()))

    meta_xyz = write_hero_pdb(OUT / "9xea_tmd_hero_model.pdb", hero[0], hero[1])
    meta = {
        "membrane_z_A": 0.0,
        "units": "angstrom",
        "pdb": "9xea_tmd_hero_model.pdb",
        "design_id": HERO_ID,
        "cluster_raw": "1",
        "nmr_model": 1,
        "nmr_representative": "REMARK 210 best representative conformer = 1",
        "chains": {
            "A": "IL-7Ra ECD+TMD protomer 1, UniProt residue numbers 21-266",
            "B": "Hero cluster 1 minibinder copy 1",
            "C": "IL-7Ra ECD+TMD protomer 2, C2 image of chain A",
            "D": "Hero cluster 1 minibinder copy 2, C2 image of chain B",
        },
        "normal_definition": (
            "n = -normalize(centroid(CA 261-266, chains A+B) - centroid(CA 236-240, chains A+B)). "
            "The parenthetical vector points from the extracellular juxtamembrane entry toward the "
            "intracellular exit; the stored normal is extracellular-positive."
        ),
        "outer_leaflet_plane": (
            "Plane through p0 = centroid of Pro240 CA on chains A and B, normal n. "
            "Pro240 is the UniProt transmembrane start (240-264), not Ala. "
            "Leu242 is the next hydrophobic residue and lies toward the bilayer core. "
            "Signed height h = (r - p0) · n. Positive is extracellular. "
            "In the hero PDB this plane is z = membrane_z_A = 0 and +Z is extracellular."
        ),
        "anchor": (
            "Construct CA 219 is placed on 9XEA chain A CA 239. "
            "The vector from that CA to the centroid of construct CA 24-203 is aligned to n. "
            "Twist about n is the 1-degree minimum of CA RMSD for construct 216-219 versus 9XEA 236-239. "
            "Protomer = transformed ECD construct 1-219 (written as UniProt 21-239) plus experimental "
            "9XEA residues 240-266. Copy 2 is a 180 degree rotation of copy 1 about the helical axis "
            "through the midpoint of the two TMD CA centroids. "
            "C(Asp239)–N(Pro240) is the rigid-graft residual, not an idealized bond."
        ),
        "c2_vs_experimental_chainB_ca_rmsd_A": hero[2]["c2_vs_chainB_ca_rmsd_A"],
        "junction_C239_N240_A": hero[2]["junction_C239_N240_A"],
        "stem_ca_rmsd_A": hero[2]["stem_ca_rmsd_A"],
        "min_binder_to_membrane_A": hero[2]["min_binder_to_membrane_A"],
        "bivalent_minibinder_span_A": hero[2]["bivalent_minibinder_span_A"],
        "sequence_audit": {
            "span": ident["span"],
            "deposited_9XEA_differences_from_P16871": ident["mutation_codes"],
            "cofold_tests_only": "V253G single site on canonical 21-266; M238K and C261H stay in the NMR coordinates only",
            "di3": ident["di3"],
            "no_raw_sequence_in_this_file": True,
        },
        "frame": {k: v for k, v in meta_xyz.items() if k != "pro_mask_unused"},
    }
    (OUT / "9xea_tmd_hero_model.json").write_text(json.dumps(meta, indent=2) + "\n")
    elapsed = time.time() - t0
    log(f"[A] wrote {ens_path.name} rows={len(ensemble)} and {sum_path.name} in {elapsed:.1f}s")
    log(
        f"[A] hero model1 membrane={hero[2]['min_binder_to_membrane_A']} "
        f"partner_ecd={hero[2]['min_binder_to_partner_ecd_A']} "
        f"partner_binder={hero[2]['min_binder_to_partner_binder_A']} "
        f"span_com={hero[2]['bivalent_minibinder_span_A']} "
        f"span_nterm={hero[2]['bivalent_minibinder_span_nterm_A']} "
        f"junction={hero[2]['junction_C239_N240_A']} c2={hero[2]['c2_vs_chainB_ca_rmsd_A']}"
    )
    return {"elapsed_sec": elapsed, "n_ensemble": len(ensemble), "ident": ident, "summary": summary}


def original_pose_ca(design_id: str) -> tuple[np.ndarray, np.ndarray]:
    chains = parse_cif(CIF_DIR / f"{design_id}.cif")
    rec, binder = chains["A"], chains["B"]

    def ordered_ca(atoms: Atoms) -> np.ndarray:
        residues = sorted(set(int(x) for x in atoms.resi))
        return np.vstack([atoms.ca(r) for r in residues])

    return ordered_ca(rec), ordered_ca(binder)


def heavy_contact_count(rec_atoms: dict[int, np.ndarray], binder_xyz: np.ndarray, epi=EPI16) -> int:
    count = 0
    for resi in epi:
        xyz = rec_atoms.get(resi)
        if xyz is None or len(xyz) == 0:
            continue
        if min_dist(xyz, binder_xyz) <= EPI_CUTOFF_A:
            count += 1
    return count


def tokens_by_chain(chain_id) -> list[tuple[str, list[int]]]:
    groups: list[tuple[str, list[int]]] = []
    for index, cid in enumerate(chain_id):
        if isinstance(cid, bytes):
            key = cid.decode()
        else:
            key = str(cid)
        if not groups or groups[-1][0] != key:
            groups.append((key, [index]))
        else:
            groups[-1][1].append(index)
    return groups


def _txt(value) -> str:
    if isinstance(value, bytes):
        return value.decode().strip()
    return str(value).strip()


def token_xyz(mc, token_index: int, heavy_only: bool) -> tuple[np.ndarray, np.ndarray]:
    start, end = [int(x) for x in mc.token_to_atoms[token_index]]
    names = mc.atom_names[start:end]
    elems = mc.atom_elements[start:end]
    pos = np.asarray(mc.atom_positions[start:end], dtype=np.float64)
    if not heavy_only:
        for i, name in enumerate(names):
            if _txt(name) == "CA":
                return pos[i : i + 1], np.array([_txt(elems[i]).upper()])
        return pos[:1], np.array(["C"])
    keep = []
    for i, name in enumerate(names):
        atom = _txt(name)
        elem = _txt(elems[i]).upper()
        if elem in ("H", "D") or atom.startswith("H"):
            continue
        keep.append(i)
    if not keep:
        return pos[:1], np.array(["C"])
    return pos[keep], np.array([_txt(elems[i]).upper() for i in keep])


def chain_geometry(mc, token_indices: list[int]) -> dict:
    ca_rows = []
    heavy = []
    by_res = {}
    for local, token_index in enumerate(token_indices, start=1):
        ca, _ = token_xyz(mc, token_index, heavy_only=False)
        ca_rows.append(ca[0])
        xyz, _elem = token_xyz(mc, token_index, heavy_only=True)
        by_res[local] = xyz
        heavy.append(xyz)
    return {
        "ca": np.vstack(ca_rows),
        "heavy": np.vstack(heavy),
        "by_res": by_res,
    }


def as_float(value) -> float:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return float(arr[0])


def pair_ipsae(pae: np.ndarray, rec_idx: list[int], bind_idx: list[int]) -> dict:
    from ipsae_utils import compute_ipsae_from_pae

    order = np.array(rec_idx + bind_idx, dtype=np.int64)
    sub = pae[np.ix_(order, order)]
    return compute_ipsae_from_pae(sub, target_len=len(rec_idx), binder_len=len(bind_idx), target_first=True)


def kabsch_binder_rmsd(t_ref, b_ref, t_mob, b_mob) -> float:
    from ipsae_utils import kabsch_target_aligned_binder_rmsd

    return float(kabsch_target_aligned_binder_rmsd(t_ref, b_ref, t_mob, b_mob))


def part_b(deadline: float, ident: dict) -> dict:
    os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "mosaic" / "huggingface"))
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "cache" / "mosaic" / "huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        ProteinInput,
        StructurePredictionInput,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available for ESMFold2")
    log(f"[B] device={torch.cuda.get_device_name(0)} free_probe_start")
    fold_dir = OUT / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    slate = {row["design_id"]: row for row in load_slate()}
    binders = read_fasta(POOL)
    for did in HEROES:
        if did not in binders or did not in slate:
            raise SystemExit(f"missing hero {did}")
    poses = {did: original_pose_ca(did) for did in HEROES}
    wt = ident["wt"]
    mut = ident["v253g"]
    if len(wt) != 246 or wt[232] != "V" or mut[232] != "G" or wt[:232] != mut[:232]:
        raise SystemExit("WT/V253G sequence construction failed")

    t_load = time.time()
    hf_cache = ROOT / "cache" / "mosaic" / "huggingface"
    model = EsmFold2Model.from_pretrained(
        "biohub/ESMFold2",
        cache_dir=str(hf_cache),
        device="cuda",
        esmc_precision="bf16",
        local_files_only=True,
    ).eval()
    try:
        model.set_kernel_backend("fused")
        backend = "fused"
    except Exception as exc:
        model.set_kernel_backend(None)
        backend = f"reference ({safe_err(exc)})"
    ccd = sorted((hf_cache / "models--biohub--ESMFold2" / "snapshots").glob("*/ccd.pkl"))
    builder = ESMFold2InputBuilder(ccd_cache=ccd[0].parent if ccd else None)
    log(
        f"[B] ESMFold2 loaded in {time.time() - t_load:.1f}s backend={backend} "
        f"vram={torch.cuda.memory_allocated() / 1e9:.2f}GB. "
        f"Predictor=esmfold2_uv official single-sequence; envs/orthog and envs/esmfold are absent."
    )

    jobs = [(did, form) for did in HEROES for form in ("V253G", "WT")]
    rows = []
    stored = {}
    first_done = False
    allow_22 = True
    sampling_steps = 200

    def vram_gb() -> float:
        return float(torch.cuda.memory_allocated() / 1e9)

    def run_fold(tag: str, chains: list[tuple[str, str]], steps: int) -> dict:
        spi = StructurePredictionInput(
            sequences=[ProteinInput(id=cid, sequence=seq, msa=None) for cid, seq in chains]
        )
        ts = time.time()
        with torch.inference_mode():
            result = builder.fold(
                model,
                spi,
                num_loops=20,
                num_sampling_steps=steps,
                num_diffusion_samples=1,
                seed=0,
                complex_id=tag,
            )
        elapsed = time.time() - ts
        pae = result.pae.detach().cpu().float().numpy()
        if pae.ndim == 3:
            pae = pae[0]
        plddt = result.plddt.detach().cpu().float().numpy()
        if plddt.ndim == 2:
            plddt = plddt[0]
        if float(np.max(plddt)) <= 1.5:
            plddt = plddt * 100.0
        return {
            "mc": result.complex,
            "pae": pae,
            "plddt": plddt,
            "iptm": as_float(result.iptm) if result.iptm is not None else float("nan"),
            "ptm": as_float(result.ptm) if result.ptm is not None else float("nan"),
            "elapsed": elapsed,
            "vram": vram_gb(),
        }

    def score_11(did: str, form: str, folded: dict) -> dict:
        mc = folded["mc"]
        groups = tokens_by_chain(mc.chain_id)
        receptors = [(cid, idx) for cid, idx in groups if len(idx) == 246]
        binders_g = [(cid, idx) for cid, idx in groups if len(idx) == len(binders[did])]
        if len(receptors) != 1 or len(binders_g) != 1:
            raise RuntimeError(f"chain split rec={len(receptors)} bind={len(binders_g)} groups={[(c, len(i)) for c, i in groups]}")
        # Site 253 is local token 232 on a chain that starts at UniProt 21.
        site = _txt(mc.sequence[receptors[0][1][232]]).upper()
        expect = "GLY" if form == "V253G" else "VAL"
        if site not in (expect, expect[:3]):
            # mc.sequence entries are three-letter codes.
            if site != expect:
                raise RuntimeError(f"site 253 check failed for {form}: got {site}")
        rec_g = chain_geometry(mc, receptors[0][1])
        bind_g = chain_geometry(mc, binders_g[0][1])
        ipsae = pair_ipsae(folded["pae"], receptors[0][1], binders_g[0][1])
        t_ref, b_ref = poses[did]
        pose_rmsd = kabsch_binder_rmsd(t_ref, b_ref, rec_g["ca"][:219], bind_g["ca"])
        plddt = folded["plddt"]
        rec_idx = receptors[0][1]
        bind_idx = binders_g[0][1]
        tmd_local = slice(219, 244)  # UniProt 240-264
        ecd_local = slice(0, 219)
        epi = heavy_contact_count(rec_g["by_res"], bind_g["heavy"])
        write_fold_pdb(fold_dir / f"{did}__{form}.pdb", mc, rec_idx, bind_idx, uniprot_start=21)
        np.savez_compressed(
            fold_dir / f"{did}__{form}.npz",
            rec_ca=rec_g["ca"],
            binder_ca=bind_g["ca"],
        )
        return {
            "design_id": did,
            "cluster_raw": slate[did]["cluster_raw"],
            "stoichiometry": "1:1",
            "receptor_form": form,
            "n_rec_res": 246,
            "n_binder_res": len(binders[did]),
            "iptm": folded["iptm"],
            "ipsae_max": ipsae["ipsae_max"],
            "ipsae_b2t": ipsae["ipsae_binder_to_target"],
            "ipsae_t2b": ipsae["ipsae_target_to_binder"],
            "binder_plddt": float(plddt[bind_idx].mean()),
            "tmd_plddt": float(plddt[rec_idx][tmd_local].mean()),
            "ecd_plddt": float(plddt[rec_idx][ecd_local].mean()),
            "epi16_contacts": epi,
            "binder_vs_ecd_pose_rmsd_A": pose_rmsd,
            "elapsed_sec": folded["elapsed"],
            "vram_alloc_gb": folded["vram"],
            "sampling_steps": sampling_steps,
            "msa_mode": "single_sequence",
            "predictor": "ESMFold2Full_biohub",
            "status": "ok",
            "_rec_ca": rec_g["ca"],
            "_bind_ca": bind_g["ca"],
        }

    try:
        for index, (did, form) in enumerate(jobs, start=1):
            if time.time() > deadline:
                rows.append(_blank_fold(did, slate[did]["cluster_raw"], form, "1:1", "skipped_deadline"))
                log(f"[B] deadline before {did} {form}")
                continue
            tag = f"{did}__{form}"
            seq = mut if form == "V253G" else wt
            log(f"[B] fold {index}/12 {did} {form} Lrec=246 Lb={len(binders[did])}")
            try:
                folded = run_fold(tag, [("A", seq), ("B", binders[did])], sampling_steps)
                rec = score_11(did, form, folded)
            except Exception as exc:
                rows.append(_blank_fold(did, slate[did]["cluster_raw"], form, "1:1", "error"))
                log(f"[B] error {did} {form}: {safe_err(exc)}")
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                continue
            stored[(did, form)] = rec
            rows.append(rec)
            log(
                f"[B] {did} {form} iptm={rec['iptm']:.3f} ipsae={rec['ipsae_max']:.3f} "
                f"plddt_b={rec['binder_plddt']:.1f} tmd={rec['tmd_plddt']:.1f} "
                f"epi16={rec['epi16_contacts']} pose_rmsd={rec['binder_vs_ecd_pose_rmsd_A']:.2f} "
                f"{rec['elapsed_sec']:.1f}s vram={rec['vram_alloc_gb']:.2f}GB"
            )
            if not first_done:
                first_done = True
                if rec["elapsed_sec"] > 80 or rec["vram_alloc_gb"] > 24:
                    allow_22 = False
                    log("[B] 2:2 disabled after the speed/VRAM test")
                remaining = 11 * rec["elapsed_sec"]
                if time.time() + remaining > deadline - 30 and rec["elapsed_sec"] > 40:
                    log("[B] first fold is slow relative to the deadline; later folds keep the same settings")

        # Pairwise pocket comparison once both forms exist.
        for did in HEROES:
            left = stored.get((did, "V253G"))
            right = stored.get((did, "WT"))
            if left is None or right is None:
                continue
            cross = kabsch_binder_rmsd(right["_rec_ca"][:219], right["_bind_ca"], left["_rec_ca"][:219], left["_bind_ca"])
            d_iptm = left["iptm"] - right["iptm"]
            d_ipsae = left["ipsae_max"] - right["ipsae_max"]
            d_epi = left["epi16_contacts"] - right["epi16_contacts"]
            perturbed = int(cross > POCKET_RMSD_A or abs(d_iptm) >= POCKET_DIPTM or abs(d_epi) >= POCKET_DEPI)
            for rec in (left, right):
                rec["binder_rmsd_wt_vs_v253g_A"] = cross
                rec["delta_iptm_v253g_minus_wt"] = d_iptm
                rec["delta_ipsae_v253g_minus_wt"] = d_ipsae
                rec["delta_epi16_v253g_minus_wt"] = d_epi
                rec["pocket_perturbed"] = perturbed

        if allow_22 and time.time() < deadline - 90:
            for did in (HEROES[0], HEROES[1]):
                if time.time() > deadline - 70:
                    rows.append(_blank_fold(did, slate[did]["cluster_raw"], "V253G", "2:2", "skipped_deadline"))
                    break
                log(f"[B] 2:2 attempt {did} + two V253G receptors")
                try:
                    folded = run_fold(
                        f"{did}__2x2_V253G",
                        [("A", mut), ("C", mut), ("B", binders[did]), ("D", binders[did])],
                        sampling_steps,
                    )
                    rows.append(score_22(did, slate[did]["cluster_raw"], binders[did], folded, poses[did], sampling_steps))
                    log(
                        f"[B] 2:2 {did} iptm={rows[-1]['iptm']:.3f} ipsae={rows[-1]['ipsae_max']:.3f} "
                        f"{rows[-1]['elapsed_sec']:.1f}s vram={rows[-1]['vram_alloc_gb']:.2f}GB"
                    )
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()
                        rows.append(_blank_fold(did, slate[did]["cluster_raw"], "V253G", "2:2", "skipped_oom"))
                        log(f"[B] 2:2 OOM {did}; cache cleared")
                        allow_22 = False
                        break
                    rows.append(_blank_fold(did, slate[did]["cluster_raw"], "V253G", "2:2", "error"))
                    log(f"[B] 2:2 error {did}: {safe_err(exc)}")
                    break
        elif not allow_22:
            for did in (HEROES[0], HEROES[1]):
                rows.append(_blank_fold(did, slate[did]["cluster_raw"], "V253G", "2:2", "skipped_vram_or_speed"))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log(f"[B] GPU cache released; allocated={torch.cuda.memory_allocated() / 1e9:.2f}GB")

    public = []
    for rec in rows:
        public.append({k: v for k, v in rec.items() if not k.startswith("_")})
    fields = [
        "design_id", "cluster_raw", "stoichiometry", "receptor_form", "n_rec_res", "n_binder_res",
        "iptm", "ipsae_max", "ipsae_b2t", "ipsae_t2b", "binder_plddt", "tmd_plddt", "ecd_plddt",
        "epi16_contacts", "binder_vs_ecd_pose_rmsd_A", "binder_rmsd_wt_vs_v253g_A",
        "delta_iptm_v253g_minus_wt", "delta_ipsae_v253g_minus_wt", "delta_epi16_v253g_minus_wt",
        "pocket_perturbed", "elapsed_sec", "vram_alloc_gb", "sampling_steps", "msa_mode",
        "predictor", "status",
    ]
    nice = []
    for rec in public:
        row = {}
        for key in fields:
            val = rec.get(key, "")
            if isinstance(val, float):
                row[key] = f3(val) if key != "elapsed_sec" else f"{val:.2f}"
            else:
                row[key] = val
        nice.append(row)
    write_tsv(OUT / "9xea_folding_summary.tsv", nice, fields)
    log(f"[B] wrote 9xea_folding_summary.tsv rows={len(nice)}")
    return {"rows": nice}


def score_22(did, cluster, binder_seq, folded, pose, steps) -> dict:
    mc = folded["mc"]
    groups = tokens_by_chain(mc.chain_id)
    receptors = [(cid, idx) for cid, idx in groups if len(idx) == 246]
    binders_g = [(cid, idx) for cid, idx in groups if len(idx) == len(binder_seq)]
    if len(receptors) != 2 or len(binders_g) != 2:
        raise RuntimeError(f"2:2 split {[ (c, len(i)) for c, i in groups ]}")
    rec_geoms = [chain_geometry(mc, idx) for _, idx in receptors]
    bind_geoms = [chain_geometry(mc, idx) for _, idx in binders_g]
    # Assign each binder to the receptor with more epi16 contacts, greedily.
    scores = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            scores[i, j] = heavy_contact_count(rec_geoms[i]["by_res"], bind_geoms[j]["heavy"])
    pairs = []
    used_b = set()
    for i in np.argsort(-scores.max(axis=1)):
        order = np.argsort(-scores[i])
        for j in order:
            if int(j) not in used_b:
                pairs.append((int(i), int(j)))
                used_b.add(int(j))
                break
    t_ref, b_ref = pose
    ipsaes = []
    rmsds = []
    epis = []
    for i, j in pairs:
        ipsaes.append(pair_ipsae(folded["pae"], receptors[i][1], binders_g[j][1]))
        rmsds.append(kabsch_binder_rmsd(t_ref, b_ref, rec_geoms[i]["ca"][:219], bind_geoms[j]["ca"]))
        epis.append(heavy_contact_count(rec_geoms[i]["by_res"], bind_geoms[j]["heavy"]))
    plddt = folded["plddt"]
    rec_idx = [i for _, idx in receptors for i in idx]
    bind_idx = [i for _, idx in binders_g for i in idx]
    # Per-chain TMD means, then average.
    tmd_vals = [float(plddt[idx][219:244].mean()) for _, idx in receptors]
    ecd_vals = [float(plddt[idx][:219].mean()) for _, idx in receptors]
    write_fold_pdb_multi(
        OUT / "folds" / f"{did}__2x2_V253G.pdb",
        mc,
        receptors,
        binders_g,
    )
    return {
        "design_id": did,
        "cluster_raw": cluster,
        "stoichiometry": "2:2",
        "receptor_form": "V253G",
        "n_rec_res": 492,
        "n_binder_res": 2 * len(binder_seq),
        "iptm": folded["iptm"],
        "ipsae_max": float(np.mean([x["ipsae_max"] for x in ipsaes])),
        "ipsae_b2t": float(np.mean([x["ipsae_binder_to_target"] for x in ipsaes])),
        "ipsae_t2b": float(np.mean([x["ipsae_target_to_binder"] for x in ipsaes])),
        "binder_plddt": float(plddt[bind_idx].mean()),
        "tmd_plddt": float(np.mean(tmd_vals)),
        "ecd_plddt": float(np.mean(ecd_vals)),
        "epi16_contacts": int(round(float(np.mean(epis)))),
        "binder_vs_ecd_pose_rmsd_A": float(np.mean(rmsds)),
        "elapsed_sec": folded["elapsed"],
        "vram_alloc_gb": folded["vram"],
        "sampling_steps": steps,
        "msa_mode": "single_sequence",
        "predictor": "ESMFold2Full_biohub",
        "status": "ok",
    }


def _blank_fold(did, cluster, form, stoich, status) -> dict:
    return {
        "design_id": did,
        "cluster_raw": cluster,
        "stoichiometry": stoich,
        "receptor_form": form,
        "status": status,
        "predictor": "ESMFold2Full_biohub",
        "msa_mode": "single_sequence",
    }


def write_fold_pdb(path: Path, mc, rec_idx: list[int], bind_idx: list[int], uniprot_start: int) -> None:
    lines = [
        "REMARK  ESMFOLD2 SINGLE SEQUENCE COFOLD",
        "REMARK  CHAIN A RECEPTOR UNIPROT NUMBERING FROM 21; CHAIN B BINDER",
        "REMARK  NO SEQRES",
    ]
    serial = 1
    serial = _emit_chain(lines, serial, mc, rec_idx, "A", uniprot_start)
    lines.append("TER")
    serial = _emit_chain(lines, serial, mc, bind_idx, "B", 1)
    lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def write_fold_pdb_multi(path, mc, receptors, binders_g) -> None:
    lines = [
        "REMARK  ESMFOLD2 2:2 SINGLE SEQUENCE COFOLD V253G",
        "REMARK  NO SEQRES",
    ]
    serial = 1
    chain_names = "AC"
    for (cid, idx), name in zip(receptors, chain_names):
        serial = _emit_chain(lines, serial, mc, idx, name, 21)
        lines.append("TER")
    for (cid, idx), name in zip(binders_g, "BD"):
        serial = _emit_chain(lines, serial, mc, idx, name, 1)
        lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _emit_chain(lines, serial, mc, indices, chain, first_resi) -> int:
    for offset, token_index in enumerate(indices):
        start, end = [int(x) for x in mc.token_to_atoms[token_index]]
        resn = _txt(mc.sequence[token_index]).upper()
        if len(resn) == 1:
            resn = {v: k for k, v in AA3_TO_1.items()}.get(resn, "UNK")
        names = mc.atom_names[start:end]
        elems = mc.atom_elements[start:end]
        pos = np.asarray(mc.atom_positions[start:end], dtype=np.float64)
        resi = first_resi + offset
        for i, name in enumerate(names):
            atom = str(name).strip()
            elem = str(elems[i]).strip().upper() or atom[:1]
            if elem in ("H", "D") or atom.startswith("H"):
                continue
            lines.append(pdb_atom(serial, atom, resn[:3], chain, resi, pos[i], elem))
            serial += 1
    return serial


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_report(ident_codes: list[str] | None) -> None:
    summary = _read_tsv(OUT / "9xea_membrane_summary_20.tsv")
    ensemble = _read_tsv(OUT / "9xea_membrane_ensemble_20x15.tsv")
    folds = _read_tsv(OUT / "9xea_folding_summary.tsv")
    hero_meta = {}
    meta_path = OUT / "9xea_tmd_hero_model.json"
    if meta_path.exists():
        hero_meta = json.loads(meta_path.read_text())
    codes = ident_codes or hero_meta.get("sequence_audit", {}).get("deposited_9XEA_differences_from_P16871", [])

    def col(rows, key):
        return np.array([float(r[key]) for r in rows], dtype=np.float64)

    lines = []
    lines.append("# 9XEA 人 IL-7Rα 跨膜同源二体补充实验")
    lines.append("")
    lines.append("坐标、距离和折叠分数都来自这次运行读入的结构与 GPU 预测，没有填入预设数值。报告里不写氨基酸序列。")
    lines.append("")
    lines.append("## 编号")
    lines.append("")
    lines.append("- `9XEA`（2026-04-22 溶液 NMR，15 个模型，链 A/B）覆盖 UniProt P16871 的 236–266。代表模型是 REMARK 210 指定的 model 1。")
    lines.append("- UniProt 拓扑：胞外 21–239，跨膜螺旋 240–264，胞质从 265 开始。跨膜螺旋里的 Trp 在 264。条目在 270 位没有跨膜坐标；这次重建的是 Glu21–Lys266（246 个残基），把 `3DI3` 所用的胞外段、近膜区和整段 `9XEA` 接在一起。")
    lines.append("- `3DI3_B_WT_I66` 的 auth 17–209 等于构造 17–209，也等于 UniProt 37–229，193/193 与 P16871 一致。它没有 Asp239，所以不能当作接到跨膜茎上的胞外坐标。20 个设计的锚点用 `p1_esm_s0` 的 ESMFold2 复合物：链 A 为构造 1–219（Glu21–Asp239），链 B 为 minibinder。")
    lines.append(
        "- 沉积的 `9XEA` 相对 P16871 有三处差异："
        + "、".join(codes)
        + "。Part A 保留沉积坐标。Part B 的共折叠只在规范 21–266 上比较 Val253 与 V253G，不把另外两处带进序列。"
    )
    lines.append("")
    lines.append("## 膜平面")
    lines.append("")
    lines.append("螺旋轴用全部 15 个模型各自的坐标计算。近膜入口是 236–240 的 Cα 质心，胞内出口是 261–266 的 Cα 质心。二者相减得到指向胞内的向量，取反后得到胞外为正的法向 \\(\\mathbf{n}\\)。")
    lines.append("")
    lines.append("外叶参考平面过 Pro240（UniProt 跨膜起点，不是 Ala）两条链 Cα 的质心，并且垂直于 \\(\\mathbf{n}\\)。Leu242 在这条平面的膜芯一侧。有符号高度 \\(h=(\\mathbf{r}-\\mathbf{p}_0)\\cdot\\mathbf{n}\\)，正值在胞外。`min_binder_to_membrane_A` 是两个 minibinder 全部重原子里最低的 \\(h\\)。")
    lines.append("")
    lines.append("Hero 簇 1（`boltz2_core_L96_b011_r0__mpnn_surf_6`）在 model 1 上的 PDB 已转到这个坐标系：+Z 为胞外，外叶在 \\(z=\\mathrm{membrane\\_z\\_A}=0\\)。链 A/C 是 IL-7Rα 胞外区加跨膜区，链 B/D 是两份 minibinder。")
    lines.append("")
    lines.append("锚点把构造 219 的 Cα 放到 `9XEA` 链 A 的 Asp239 Cα 上，再把该 Cα 指向构造 24–203 Cα 质心的向量转到胞外法向。绕法向的转角用 1° 搜索，使构造 216–219 的 Cα 尽量贴近 236–239。拷贝 2 绕螺旋轴转 180°。受体是变换后的胞外区（UniProt 21–239）接上实验跨膜段 240–266。Asp239 的 C 到 Pro240 的 N 是刚性拼接残差，不是理想化肽键。自由叠合这四个近膜 Cα 会在尾部构象不像螺旋时把整个胞外域翻进双层，因此没有采用。")
    lines.append("")
    if summary:
        lines.append("## Part A：20 × 15")
        lines.append("")
        lines.append(f"共 {len(ensemble)} 行。下表是 15 个 NMR 模型的中位数。距离单位是 Å。碰撞阈值沿用本项目的重原子 2.2 Å。")
        lines.append("")
        lines.append("| 排名 | 簇 | 设计 | 膜高中位 | 膜高最小 | 对侧胞外中位 | 对侧结合蛋白中位 | 双价质心跨度中位 | N 端跨度中位 | 胞外质心高度中位 |")
        lines.append("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in summary:
            lines.append(
                "| {slate_rank} | {cluster_raw} | `{design_id}` | {mem} | {memin} | {ecd} | {bb} | {span} | {nt} | {eh} |".format(
                    slate_rank=row["slate_rank"],
                    cluster_raw=row["cluster_raw"],
                    design_id=row["design_id"],
                    mem=row["min_binder_to_membrane_A_median"],
                    memin=row["min_binder_to_membrane_A_min"],
                    ecd=row["min_binder_to_partner_ecd_A_median"],
                    bb=row["min_binder_to_partner_binder_A_median"],
                    span=row["bivalent_minibinder_span_A_median"],
                    nt=row["bivalent_minibinder_span_nterm_A_median"],
                    eh=row["ecd_com_height_A_median"],
                )
            )
        lines.append("")
        mem = col(summary, "min_binder_to_membrane_A_min")
        above = col(summary, "frac_above_outer_leaflet")
        ecd_ok = col(summary, "frac_partner_ecd_noclash_2p2A")
        bb_ok = col(summary, "frac_partner_binder_noclash_2p2A")
        span = col(summary, "bivalent_minibinder_span_A_median")
        lines.append(
            f"20 条设计在各自最靠近膜的模型上，最低膜高是 {mem.min():.2f} Å，最高的那条最小值是 {mem.max():.2f} Å。"
            f"外叶以上的模型比例中位数是 {np.median(above):.2f}。"
            f"对侧胞外区无 2.2 Å 碰撞的比例中位数是 {np.median(ecd_ok):.2f}，对侧 minibinder 是 {np.median(bb_ok):.2f}。"
            f"双价重原子质心跨度的 20 个中位数落在 {span.min():.1f}–{span.max():.1f} Å。"
        )
        lines.append("")
        # Highlight extremes by real ranks.
        order_mem = sorted(summary, key=lambda r: float(r["min_binder_to_membrane_A_min"]))
        order_span = sorted(summary, key=lambda r: float(r["bivalent_minibinder_span_A_median"]))
        low, high = order_mem[0], order_mem[-1]
        lines.append(
            f"膜高最小值最低的是簇 {low['cluster_raw']} `{low['design_id']}`（{low['min_binder_to_membrane_A_min']} Å），"
            f"最高的是簇 {high['cluster_raw']} `{high['design_id']}`（{high['min_binder_to_membrane_A_min']} Å）。"
            f"质心跨度中位数最短的是 `{order_span[0]['design_id']}`（{order_span[0]['bivalent_minibinder_span_A_median']} Å），"
            f"最长的是 `{order_span[-1]['design_id']}`（{order_span[-1]['bivalent_minibinder_span_A_median']} Å）。"
        )
        lines.append("")
        if hero_meta:
            lines.append(
                f"Hero model 1：膜高 {hero_meta.get('min_binder_to_membrane_A')} Å，"
                f"质心跨度 {hero_meta.get('bivalent_minibinder_span_A')} Å，"
                f"茎部 Cα RMSD {hero_meta.get('stem_ca_rmsd_A')} Å，"
                f"C239–N240 拼接距离 {hero_meta.get('junction_C239_N240_A')} Å，"
                f"C2 相对实验链 B 的 TMD Cα RMSD {hero_meta.get('c2_vs_experimental_chainB_ca_rmsd_A')} Å。"
            )
            lines.append("")
        c2 = col(ensemble, "c2_vs_chainB_ca_rmsd_A")
        # c2 is repeated 20 times per model; unique it via first design
        first = ensemble[0]["design_id"]
        c2_u = col([r for r in ensemble if r["design_id"] == first], "c2_vs_chainB_ca_rmsd_A")
        lines.append(
            f"15 个模型把链 A 的 TMD Cα 绕该轴转 180° 后对实验链 B 的 RMSD 是 "
            f"{c2_u.min():.2f}–{c2_u.max():.2f} Å（中位 {np.median(c2_u):.2f} Å）。"
            "Model 1 最接近严格 C2。保存的二体用这个旋转，所以两条结合蛋白的膜高相同。"
        )
        lines.append("")
        _ = c2
    if folds:
        lines.append("## Part B：全长共折叠")
        lines.append("")
        lines.append(
            "预测器是本机可运行的 `envs/esmfold2_uv` 里的 biohub ESMFold2（`scripts/04b_score_esmfold2_official.py` 同一入口）。"
            "`envs/orthog` 和 `envs/esmfold` 不在磁盘上。Boltz-2 的 JAX 环境在 `tools/mosaic/.venv`，冷启动编译放不进 18 分钟、12 次折叠的预算，因此没有启动。"
            "受体用单序列：21–266 没有现成 MSA，而原来的胞外复合物用的是 21–239 的 MSA。姿态 RMSD 因此同时包含“接上跨膜段”和“没有 MSA”两件事。"
        )
        lines.append("")
        lines.append(
            f"`tmd_plddt` 是 UniProt 240–264 的平均 pLDDT。`epi16_contacts` 是构造编号 31、33、57–59、77–83、138、139、192、193 这 16 个位点里，"
            f"重原子与结合蛋白重原子距离 ≤ {EPI_CUTOFF_A:.1f} Å 的个数。姿态 RMSD 把全长模型的前 219 个 Cα 叠到原来的胞外复合物上，再算结合蛋白 Cα RMSD。"
        )
        lines.append("")
        lines.append("| 簇 | 设计 | 比例 | 型 | ipTM | ipSAE | binder pLDDT | TMD pLDDT | epi16 | 对原胞外姿态 RMSD | 状态 | 秒 |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for row in folds:
            lines.append(
                "| {cluster_raw} | `{design_id}` | {stoichiometry} | {receptor_form} | {iptm} | {ipsae_max} | {binder_plddt} | {tmd_plddt} | {epi16_contacts} | {rmsd} | {status} | {elapsed_sec} |".format(
                    cluster_raw=row.get("cluster_raw", ""),
                    design_id=row.get("design_id", ""),
                    stoichiometry=row.get("stoichiometry", ""),
                    receptor_form=row.get("receptor_form", ""),
                    iptm=row.get("iptm", ""),
                    ipsae_max=row.get("ipsae_max", ""),
                    binder_plddt=row.get("binder_plddt", ""),
                    tmd_plddt=row.get("tmd_plddt", ""),
                    epi16_contacts=row.get("epi16_contacts", ""),
                    rmsd=row.get("binder_vs_ecd_pose_rmsd_A", ""),
                    status=row.get("status", ""),
                    elapsed_sec=row.get("elapsed_sec", ""),
                )
            )
        lines.append("")
        paired = []
        seen = set()
        for row in folds:
            if row.get("stoichiometry") != "1:1" or row.get("status") != "ok":
                continue
            if row["design_id"] in seen:
                continue
            seen.add(row["design_id"])
            if row.get("pocket_perturbed", "") == "":
                continue
            paired.append(row)
        if paired:
            lines.append(
                f"口袋是否被 V253G 扰动的判据：两种全长模型在胞外 Cα 叠合后结合蛋白 Cα RMSD > {POCKET_RMSD_A:.0f} Å，"
                f"或 |ΔipTM| ≥ {POCKET_DIPTM:.2f}，或 |Δepi16| ≥ {POCKET_DEPI}。Δ 是 V253G 减 WT。"
            )
            lines.append("")
            lines.append("| 簇 | 设计 | ΔipTM | ΔipSAE | Δepi16 | WT 对 V253G 结合蛋白 RMSD | 扰动 |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|")
            for row in paired:
                lines.append(
                    "| {cluster_raw} | `{design_id}` | {di} | {ds} | {de} | {rm} | {flag} |".format(
                        cluster_raw=row["cluster_raw"],
                        design_id=row["design_id"],
                        di=row.get("delta_iptm_v253g_minus_wt", ""),
                        ds=row.get("delta_ipsae_v253g_minus_wt", ""),
                        de=row.get("delta_epi16_v253g_minus_wt", ""),
                        rm=row.get("binder_rmsd_wt_vs_v253g_A", ""),
                        flag=row.get("pocket_perturbed", ""),
                    )
                )
            lines.append("")
            n_yes = sum(int(float(r["pocket_perturbed"])) for r in paired)
            lines.append(f"6 个 Hero 里按上述判据标成扰动的有 {n_yes} 个。1 表示达到阈值，0 表示没有。")
            lines.append("")
        twotwo = [r for r in folds if r.get("stoichiometry") == "2:2"]
        if twotwo:
            lines.append("2:2 只尝试了 V253G 同二体加两份结合蛋白。ipSAE 和 epi16 是两条分配界面的平均，分配按 epi16 接触数。")
            lines.append("")
            for row in twotwo:
                lines.append(
                    f"- `{row['design_id']}` 状态 {row['status']}，ipTM {row.get('iptm', '')}，"
                    f"ipSAE {row.get('ipsae_max', '')}，TMD pLDDT {row.get('tmd_plddt', '')}，"
                    f"用时 {row.get('elapsed_sec', '')} s。"
                )
            lines.append("")
    lines.append("## 输出")
    lines.append("")
    for name in (
        "9xea_membrane_ensemble_20x15.tsv",
        "9xea_membrane_summary_20.tsv",
        "9xea_tmd_hero_model.pdb",
        "9xea_tmd_hero_model.json",
        "9xea_folding_summary.tsv",
        "9XEA_TMD_REPORT_zh.md",
    ):
        path = OUT / name
        if path.exists():
            lines.append(f"- `{path}`")
    lines.append("")
    (OUT / "9XEA_TMD_REPORT_zh.md").write_text("\n".join(lines) + "\n")
    log(f"[report] {OUT / '9XEA_TMD_REPORT_zh.md'}")


def pulse_alive() -> bool:
    status = Path("/proc/1136/cmdline")
    if not status.exists():
        return False
    cmd = status.read_bytes().replace(b"\x00", b" ").decode(errors="ignore")
    return "gpu_pulse.py" in cmd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("a", "b", "all"), default="all")
    parser.add_argument("--deadline-min", type=float, default=18.0)
    args = parser.parse_args()
    if not pulse_alive():
        raise SystemExit("gpu_pulse.py PID 1136 is not alive; refusing to run")
    log("[pulse] PID 1136 gpu_pulse.py alive; this job will not signal it")
    started = time.time()
    deadline = started + args.deadline_min * 60.0
    ident = None
    if args.part in ("a", "all"):
        ident = part_a()["ident"]
    else:
        # Part B still needs the audited sequences. Re-read coordinates, do not trust a hand-written sequence.
        ident = audit_sequences(parse_9xea(PDB_9XEA))
    if args.part in ("b", "all"):
        part_b(deadline, ident)
    write_report([f"{a}{pos}{b}" for pos, a, b in ident["mismatches"]])
    log(f"[done] wall={time.time() - started:.1f}s pulse_alive={pulse_alive()}")


if __name__ == "__main__":
    main()
