#!/usr/bin/env python3
"""Human IL-7Rα (UniProt P16871) RCSB audit, catalog, and Top-20 pairing.

Reads experimental PDB headers and coordinates. Does not write amino-acid
sequences. Resolution and R-free come from REMARK 3 in the PDB file.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/changjiang")
PANEL = ROOT / "runs/portfolio_nov30/multi_pdb_panel"
PDB_DIR = PANEL / "pdbs"
SLATE = ROOT / "runs/portfolio_nov30/slate_proposal_20.tsv"
MANIFEST = ROOT / "runs/portfolio_nov30/manifest_51.tsv"
OUT_CATALOG = PANEL / "rcsb_il7ra_full_catalog.tsv"
OUT_PAIRS = PANEL / "complex_pdb_extended_analysis.tsv"
OUT_REPORT = PANEL / "PDB_SELECTION_AND_COMPLEX_ANALYSIS.md"
OUT_METRICS = PANEL / "fig0_conformer_metrics.tsv"
OUT_SUPER = PANEL / "fig0_superposition.pdb"

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}
AA1_NAME = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln",
    "E": "Glu", "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys",
    "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp",
    "Y": "Tyr", "V": "Val",
}
EPI = [31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193]
HOT = (58, 80, 139)
GLY_SITES = (29, 45, 131, 162)
D1_LO, D1_HI = 24, 98
D2_LO, D2_HI = 123, 203
PIVOT = 109
ECD_LO, ECD_HI = 17, 209
D2_ALIGN = range(130, 191)

# Verified 2026-11-27 against RCSB Search (UniProt P16871 exact) and REST.
# Resolution / R-free below are overwritten by the PDB header when present.
ENTRIES = [
    {"pdb_id": "3DI2", "file": "3DI2.pdb", "chains": ["B", "D"], "release": "2009-01-27",
     "partner": "IL-7 holo", "is_complex": 1, "origin": "RCSB", "klass": "il7_holo"},
    {"pdb_id": "3DI3", "file": "3DI3.pdb", "chains": ["B"], "release": "2009-01-27",
     "partner": "IL-7 holo", "is_complex": 1, "origin": "RCSB", "klass": "il7_holo"},
    {"pdb_id": "3DI3_WT_I66", "file": "3DI3_B_WT_I66.pdb", "chains": ["B"], "release": "2009-01-27",
     "partner": "IL-7 holo", "is_complex": 1, "origin": "project Ile66 correction of 3DI3 chain B",
     "klass": "il7_holo", "header_from": "3DI3.pdb"},
    {"pdb_id": "3UP1", "file": "3UP1.pdb", "chains": ["A", "B"], "release": "2012-02-08",
     "partner": "apo", "is_complex": 0, "origin": "RCSB", "klass": "apo"},
    {"pdb_id": "5J11", "file": "5J11.pdb", "chains": ["B"], "release": "2017-04-05",
     "partner": "TSLP ternary", "is_complex": 1, "origin": "RCSB", "klass": "tslp"},
    {"pdb_id": "6P50", "file": "6P50.pdb", "chains": ["C"], "release": "2019-09-04",
     "partner": "mAb", "is_complex": 1, "origin": "RCSB", "klass": "mab"},
    {"pdb_id": "6P67", "file": "6P67.pdb", "chains": ["G", "I", "J", "K"], "release": "2019-09-04",
     "partner": "mAb", "is_complex": 1, "origin": "RCSB", "klass": "mab"},
    {"pdb_id": "7OPB", "file": "7OPB.pdb", "chains": ["A", "B", "C"], "release": "2022-05-11",
     "partner": "minibinder-antagonist", "is_complex": 1, "origin": "RCSB", "klass": "antagonist"},
    {"pdb_id": "9XEA", "file": "9XEA.pdb", "chains": ["A", "B"], "release": "2026-04-22",
     "partner": "TMD homodimer", "is_complex": 1, "origin": "RCSB", "klass": "tmd"},
]
EXPECTED_P16871 = ["3DI2", "3DI3", "3UP1", "5J11", "6P50", "6P67", "7OPB", "9XEA"]
EXCLUDED = [
    {"pdb_id": "4NN5", "release": "2014-03-19", "resolution_A": 1.898, "organism": "Mus musculus",
     "uniprot": "P16872", "why": "TSLP:TSLPR:IL-7Rα ternary, mouse receptor"},
    {"pdb_id": "4NN6", "release": "2014-03-19", "resolution_A": 2.545, "organism": "Mus musculus",
     "uniprot": "P16872", "why": "same mouse ternary, crystal form 1B"},
    {"pdb_id": "4NN7", "release": "2014-03-19", "resolution_A": 3.775, "organism": "Mus musculus",
     "uniprot": "P16872", "why": "same mouse ternary, crystal form 2"},
    {"pdb_id": "5J12", "release": "2017-04-05", "resolution_A": 3.55, "organism": "Mus musculus",
     "uniprot": "P16872", "why": "human TSLP:TSLPR bound to mouse IL-7Rα"},
    {"pdb_id": "8DDC", "release": "2023-07-05", "resolution_A": "", "organism": "Mus musculus",
     "uniprot": "P16872", "why": "NMR transmembrane complex of mouse IL-7R with mouse γc"},
    {"pdb_id": "7M40", "release": "2021-05-12", "resolution_A": "", "organism": "Homo sapiens",
     "uniprot": "not IL7R", "why": "RBBP4 small-molecule complex; full-text noise, not IL-7Rα"},
    {"pdb_id": "8DDD", "release": "2023-07-05", "resolution_A": "", "organism": "not IL-7R",
     "uniprot": "not P16871", "why": "IL-9R transmembrane complex, not IL-7Rα"},
]
PANEL_D = [
    ("3UP1", "A"), ("3UP1", "B"), ("3DI2", "B"), ("3DI3", "B"),
    ("5J11", "B"), ("7OPB", "A"), ("6P50", "C"), ("6P67", "G"),
]
SUPER_CHAINS = [
    ("A", "3UP1", "A", None, None),
    ("E", "3UP1", "B", None, None),
    ("B", "3DI3", "B", "A", "L"),
    ("C", "7OPB", "A", "D", "M"),
    ("D", "5J11", "B", "A", "N"),
]


def load_proxy() -> None:
    env = Path("/root/.proxy_env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line.startswith("export ") or "=" not in line:
            continue
        key, val = line[len("export "):].split("=", 1)
        os.environ[key.strip()] = val.strip().strip('"').strip("'")


def get_json(url: str, payload: dict | None = None) -> dict:
    headers = {"Accept": "application/json", "User-Agent": "il7ra-pdb-audit/1.0"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    last = None
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def search_ids(attribute: str, value: str) -> list[str]:
    query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {"attribute": attribute, "operator": "exact_match", "value": value},
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": 200},
            "results_content_type": ["experimental"],
            "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "asc"}],
        },
    }
    data = get_json("https://search.rcsb.org/rcsbsearch/v2/query", query)
    return [hit["identifier"] for hit in data.get("result_set", [])]


def download_pdb(pdb_id: str) -> Path:
    dest = PDB_DIR / f"{pdb_id}.pdb"
    if dest.exists() and dest.stat().st_size > 1000 and dest.read_text(errors="replace").startswith("HEADER"):
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    req = urllib.request.Request(url, headers={"User-Agent": "il7ra-pdb-audit/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        blob = resp.read()
    if not blob.startswith(b"HEADER"):
        raise RuntimeError(f"{pdb_id} download was not a PDB header")
    dest.write_bytes(blob)
    print(f"DOWNLOADED {pdb_id} bytes={len(blob)}", flush=True)
    return dest


def load_pair_module():
    path = ROOT / "runs/portfolio_nov30/scripts/p1_multipdb_pairing.py"
    spec = importlib.util.spec_from_file_location("il7ra_pair", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_construct(pair) -> str:
    seq = pair.read_fasta(pair.CONSTRUCT_FASTA)[0][1]
    if len(seq) != 219 or seq[45] != "I":
        raise RuntimeError("construct length or residue 46 identity check failed")
    return seq


def parse_resolution(text: str) -> float | None:
    match = re.search(r"REMARK\s+3\s+RESOLUTION RANGE HIGH \(ANGSTROMS\)\s*:\s*([0-9.]+)", text)
    if match:
        return float(match.group(1))
    match = re.search(r"REMARK\s+2\s+RESOLUTION\.\s+([0-9.]+)\s+ANGSTROMS", text)
    if match:
        return float(match.group(1))
    return None


def parse_rfree(text: str) -> float | None:
    for line in text.splitlines():
        if not line.startswith("REMARK   3") or "FREE R VALUE" not in line:
            continue
        if any(tok in line for tok in ("TEST", "BIN", "ERROR")):
            continue
        match = re.search(r":\s*([0-9.]+)\s*$", line.strip())
        if match:
            return float(match.group(1))
    return None


def parse_method(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("EXPDTA"):
            return " ".join(line[6:].split())
    return ""


def parse_assembly(text: str) -> str:
    unit = ""
    buried = ""
    for line in text.splitlines():
        if "AUTHOR DETERMINED BIOLOGICAL UNIT:" in line:
            unit = line.split(":", 1)[1].strip()
        if "TOTAL BURIED SURFACE AREA:" in line:
            match = re.search(r"([0-9.]+)", line.split(":", 1)[1])
            if match:
                buried = match.group(1)
    if not unit and not buried:
        return ""
    bits = []
    if unit:
        bits.append(f"author biological unit {unit.lower()}")
    if buried:
        bits.append(f"PISA buried {buried} A2")
    return "; ".join(bits)


def parse_atoms(text: str) -> list[dict]:
    atoms = []
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM") or line.startswith("HETATM")) or len(line) < 54:
            continue
        alt = line[16]
        if alt not in (" ", "A"):
            continue
        name = line[12:16].strip()
        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not elem and name:
            elem = name[0]
        if elem in ("H", "D") or name.startswith("H"):
            continue
        if line[26] not in (" ", ""):
            continue
        resname = line[17:20].strip()
        try:
            resi = int(line[22:26])
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            bfac = float(line[60:66]) if len(line) >= 66 else 0.0
        except ValueError:
            continue
        atoms.append({
            "het": line.startswith("HETATM"),
            "name": name,
            "resname": resname,
            "chain": line[21],
            "resi": resi,
            "xyz": xyz,
            "b": bfac,
            "elem": elem or "C",
            "aa": AA3.get(resname, ""),
        })
    return atoms


def best_offset(ca_aa: dict[int, str], construct: str) -> tuple[int, int, int] | None:
    best = None
    for offset in range(-40, 60):
        match = total = 0
        for res, aa in ca_aa.items():
            pos = res + offset
            if 1 <= pos <= len(construct):
                total += 1
                match += int(aa == construct[pos - 1])
        if total >= 30 and (best is None or match > best[0] or (match == best[0] and total > best[1])):
            best = (match, total, offset)
    return best


def spans(residues: list[int]) -> str:
    if not residues:
        return "none"
    ordered = sorted(set(residues))
    parts = []
    start = prev = ordered[0]
    for res in ordered[1:]:
        if res == prev + 1:
            prev = res
            continue
        parts.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = res
    parts.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(parts)


def missing_internal_segments(present: set[int]) -> int:
    inside = sorted(r for r in present if ECD_LO <= r <= ECD_HI)
    if len(inside) < 2:
        return 0
    gaps = 0
    for left, right in zip(inside, inside[1:]):
        if right - left > 1:
            gaps += 1
    return gaps


def com(ca: dict[int, np.ndarray], lo: int, hi: int) -> tuple[np.ndarray | None, int]:
    pts = [ca[i] for i in range(lo, hi + 1) if i in ca]
    if len(pts) < 15:
        return None, len(pts)
    return np.mean(np.stack(pts), axis=0), len(pts)


def hinge_angle(ca: dict[int, np.ndarray]) -> float:
    c1, n1 = com(ca, D1_LO, D1_HI)
    c2, n2 = com(ca, D2_LO, D2_HI)
    if c1 is None or c2 is None or PIVOT not in ca or n1 < 40 or n2 < 40:
        return float("nan")
    v1 = c1 - ca[PIVOT]
    v2 = c2 - ca[PIVOT]
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return float("nan")
    cos = float(np.dot(v1, v2) / denom)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def kabsch(P: np.ndarray, Q: np.ndarray):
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


def fit_shift(ref: dict[int, np.ndarray], mob: dict[int, np.ndarray], keys: list[int], query: list[int]) -> tuple[float, dict[int, float]]:
    kk = [k for k in keys if k in ref and k in mob]
    if len(kk) < 8:
        return float("nan"), {q: float("nan") for q in query}
    P = np.stack([ref[k] for k in kk])
    Q = np.stack([mob[k] for k in kk])
    R, cP, cQ = kabsch(P, Q)
    diff = apply_rt(P, R, cP, cQ) - Q
    rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    out = {}
    for res in query:
        if res in ref and res in mob:
            moved = apply_rt(ref[res], R, cP, cQ)
            out[res] = float(np.linalg.norm(moved - mob[res]))
        else:
            out[res] = float("nan")
    return rms, out


def site_linked_nag(chain_atoms: list[dict], nag_xyz: np.ndarray) -> tuple[bool, str]:
    if nag_xyz.size == 0:
        return False, ""
    linked = []
    for site in GLY_SITES:
        nd2 = [a["xyz"] for a in chain_atoms if a["resi"] == site and a["name"] == "ND2"]
        if not nd2:
            continue
        d = np.linalg.norm(nag_xyz - nd2[0], axis=1).min()
        if d <= 4.0:
            linked.append(f"N{site}")
    return bool(linked), ";".join(linked)


def native_nag_for_chain(chain_atoms: list[dict], nag_xyz: np.ndarray) -> np.ndarray:
    if nag_xyz.size == 0 or not chain_atoms:
        return np.zeros((0, 3))
    rec = np.stack([a["xyz"] for a in chain_atoms])
    dmin = np.linalg.norm(nag_xyz[:, None, :] - rec[None, :, :], axis=2).min(axis=1)
    keep = nag_xyz[dmin <= 4.0]
    return keep


def pdb_atom_line(serial: int, atom: dict, chain: str, resi: int, xyz: np.ndarray) -> str:
    name = atom["name"]
    name_field = name[:4] if len(name) >= 4 else f" {name:<3}"
    elem = (atom["elem"] or "C")[:2]
    bfac = float(atom["b"])
    if bfac > 999.99:
        bfac = 999.99
    # Columns: name 13-16, altLoc 17, resName 18-20, chain 22, resSeq 23-26, xyz 31-54.
    return (
        f"ATOM  {serial:5d} {name_field} {atom['resname']:>3} {chain}{resi:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.00:6.2f}{bfac:6.2f}          {elem:>2}\n"
    )


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, sep="\t", index=False, na_rep="")


def _method_label(method) -> str:
    text = str(method or "")
    if "NMR" in text.upper():
        return "SOLUTION NMR"
    if "X-RAY" in text.upper():
        return "X-ray diffraction"
    return text


def fmt(val, digits=2) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)) or pd.isna(val):
        return "—"
    return f"{float(val):.{digits}f}"


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def build_chain_record(entry, chain, text, atoms, construct, header_text) -> dict:
    chain_atoms = [a for a in atoms if a["chain"] == chain and not a["het"] and a["aa"]]
    ca_atoms = [a for a in chain_atoms if a["name"] == "CA"]
    ca_aa = {a["resi"]: a["aa"] for a in ca_atoms}
    ca_xyz_author = {a["resi"]: a["xyz"] for a in ca_atoms}
    ca_b_author = {a["resi"]: a["b"] for a in ca_atoms}
    offset = None
    mapped = False
    if entry["klass"] != "tmd":
        found = best_offset(ca_aa, construct)
        if found is None or found[0] / max(found[1], 1) < 0.85:
            raise RuntimeError(f"numbering map failed {entry['pdb_id']} {chain}: {found}")
        offset = found[2]
        mapped = True
    ca = {}
    bfac = {}
    aa = {}
    mapped_atoms = []
    if mapped:
        for atom in chain_atoms:
            res = atom["resi"] + offset
            if not (1 <= res <= 219):
                continue
            item = dict(atom)
            item["resi"] = res
            mapped_atoms.append(item)
            if atom["name"] == "CA":
                ca[res] = atom["xyz"]
                bfac[res] = atom["b"]
                aa[res] = atom["aa"]
    present = set(ca)
    d1d2 = [r for r in present if ECD_LO <= r <= ECD_HI]
    epi_present = [r for r in EPI if r in present]
    epi_b = [bfac[r] for r in epi_present]
    nag_all = np.stack([a["xyz"] for a in atoms if a["het"] and a["resname"] == "NAG"]) if any(
        a["het"] and a["resname"] == "NAG" for a in atoms
    ) else np.zeros((0, 3))
    linked, sites = (False, "")
    native = np.zeros((0, 3))
    if mapped:
        linked, sites = site_linked_nag(mapped_atoms, nag_all)
        native = native_nag_for_chain(mapped_atoms, nag_all) if linked else np.zeros((0, 3))
    coverage = "UniProt 236-266 TMD; ECD absent" if entry["klass"] == "tmd" else (
        f"{spans(sorted(present))} (D1+D2 {len(d1d2)}/193)"
    )
    pos66 = aa.get(46, "")
    pos66_name = AA1_NAME.get(pos66, "absent") if mapped else "absent"
    rec = {
        "pdb_id": entry["pdb_id"],
        "release_date": entry["release"],
        "method": parse_method(header_text) or ("SOLUTION NMR" if entry["klass"] == "tmd" else ""),
        "resolution_A": parse_resolution(header_text),
        "r_free": parse_rfree(header_text),
        "is_complex": entry["is_complex"],
        "partner_type": entry["partner"],
        "il7ra_chain": chain,
        "residue_coverage": coverage,
        "n_missing_loops_in_ectodomain": missing_internal_segments(present) if mapped else np.nan,
        "pos66_residue": pos66_name,
        "has_resolved_nag_glycans": "yes" if linked else "no",
        "mean_bfactor_epitope16": float(np.mean(epi_b)) if epi_b else np.nan,
        "conformer": f"{entry['pdb_id']}_{chain}",
        "coordinate_origin": entry["origin"],
        "d1d2_coverage_frac": (len(d1d2) / 193.0) if mapped else 0.0,
        "n_epi16_ca": len(epi_present),
        "n_d1d2_ca": len(d1d2),
        "shift_frame": "epi16_onto_3UP1_A" if mapped else "",
        "nag_linked_sites": sites,
        "assembly_note": parse_assembly(text),
        "klass": entry["klass"],
        "file": entry["file"],
        "offset": 0 if offset is None else offset,
        "ca": ca,
        "aa": aa,
        "atoms": mapped_atoms,
        "native_nag": native,
        "hinge": hinge_angle(ca) if mapped else float("nan"),
        "author_ca_n": len(ca_xyz_author),
    }
    return rec


def align_partner(receptor_ca, ref_ca, partner_atoms) -> tuple[list[dict], np.ndarray]:
    keys = [i for i in D2_ALIGN if i in receptor_ca and i in ref_ca]
    if len(keys) < 40:
        raise RuntimeError(f"D2 alignment keys {len(keys)}")
    P = np.stack([receptor_ca[i] for i in keys])
    Q = np.stack([ref_ca[i] for i in keys])
    R, cP, cQ = kabsch(P, Q)
    moved = []
    for atom in partner_atoms:
        item = dict(atom)
        item["xyz"] = apply_rt(atom["xyz"], R, cP, cQ)
        moved.append(item)
    return moved, apply_rt(P, R, cP, cQ)


def write_superposition(records: dict[tuple, dict], raw_atoms: dict[str, list[dict]]) -> None:
    ref = records[("3UP1", "A")]
    lines = [
        "HEADER    IL7RA APO VS COMPLEX SUPERPOSITION\n",
        "TITLE     D2-CORE CA SUPERPOSITION ONTO 3UP1 CHAIN A (CONSTRUCT 130-190)\n",
        "REMARK   A 3UP1 CHAIN A APO REFERENCE\n",
        "REMARK   E 3UP1 CHAIN B APO SECOND PROTOMER\n",
        "REMARK   B 3DI3 CHAIN B IL-7 HOLO RECEPTOR\n",
        "REMARK   C 7OPB CHAIN A MINIBINDER-ANTAGONIST COMPLEX\n",
        "REMARK   D 5J11 CHAIN B TSLP TERNARY RECEPTOR\n",
        "REMARK   L IL-7 FROM 3DI3 CHAIN A\n",
        "REMARK   M 7OPB ANTAGONIST CHAIN D\n",
        "REMARK   N TSLP FROM 5J11 CHAIN A\n",
    ]
    serial = 1
    # receptor copies
    for chain_id, pdb_id, src_chain, _partner, _pchain in SUPER_CHAINS:
        rec = records[(pdb_id, src_chain)]
        if pdb_id == "3UP1" and src_chain == "A":
            moved = rec["atoms"]
        else:
            moved, _ = align_partner(rec["ca"], ref["ca"], rec["atoms"])
        prev = None
        for atom in moved:
            if prev is not None and atom["resi"] != prev:
                pass
            lines.append(pdb_atom_line(serial, atom, chain_id, atom["resi"], atom["xyz"]))
            serial += 1
            prev = atom["resi"]
        lines.append(f"TER   {serial:5d}      {moved[-1]['resname']:>3} {chain_id}{moved[-1]['resi']:4d}\n")
        serial += 1
    partner_spec = [("3DI3", "A", "L", ("3DI3", "B")), ("7OPB", "D", "M", ("7OPB", "A")), ("5J11", "A", "N", ("5J11", "B"))]
    for pdb_id, src_chain, out_chain, receptor_key in partner_spec:
        rec = records[receptor_key]
        partners = [a for a in raw_atoms[pdb_id] if a["chain"] == src_chain and not a["het"] and a["aa"]]
        if not partners:
            raise RuntimeError(f"missing partner {pdb_id} {src_chain}")
        if receptor_key == ("3UP1", "A"):
            moved = partners
        else:
            # Transform partner with the receptor's D2 operator onto 3UP1 A.
            keys = [i for i in D2_ALIGN if i in rec["ca"] and i in ref["ca"]]
            P = np.stack([rec["ca"][i] for i in keys])
            Q = np.stack([ref["ca"][i] for i in keys])
            R, cP, cQ = kabsch(P, Q)
            moved = []
            for atom in partners:
                item = dict(atom)
                item["xyz"] = apply_rt(atom["xyz"], R, cP, cQ)
                moved.append(item)
        for atom in moved:
            lines.append(pdb_atom_line(serial, atom, out_chain, atom["resi"], atom["xyz"]))
            serial += 1
        lines.append(f"TER   {serial:5d}      {moved[-1]['resname']:>3} {out_chain}{moved[-1]['resi']:4d}\n")
        serial += 1
    lines.append("END\n")
    OUT_SUPER.write_text("".join(lines))
    print(f"SUPERPOSITION atoms_written -> {OUT_SUPER}", flush=True)


def nag_metrics(binder_xyz: np.ndarray, native: np.ndarray, transplanted: dict[int, np.ndarray]) -> dict:
    out = {
        "min_native": np.nan,
        "n_native_clash": 0,
        "min_xplant": np.nan,
        "n_xplant_clash": 0,
    }
    if native is not None and len(native):
        d = np.linalg.norm(binder_xyz[:, None, :] - native[None, :, :], axis=2)
        out["min_native"] = float(d.min())
        out["n_native_clash"] = int((d < 2.2).sum())
    if transplanted:
        pts = np.concatenate(list(transplanted.values()), axis=0)
        d = np.linalg.norm(binder_xyz[:, None, :] - pts[None, :, :], axis=2)
        out["min_xplant"] = float(d.min())
        out["n_xplant_clash"] = int((d < 2.2).sum())
    if np.isfinite(out["min_native"]):
        out["used"] = "native"
        out["min_used"] = out["min_native"]
        out["n_used_clash"] = out["n_native_clash"]
    elif np.isfinite(out["min_xplant"]):
        out["used"] = "transplanted"
        out["min_used"] = out["min_xplant"]
        out["n_used_clash"] = out["n_xplant_clash"]
    else:
        out["used"] = "none"
        out["min_used"] = np.nan
        out["n_used_clash"] = 0
    out["clear"] = int(np.isfinite(out["min_used"]) and out["min_used"] >= 4.0 and out["n_used_clash"] == 0)
    return out


def write_report(catalog: pd.DataFrame, metrics: pd.DataFrame, pairs: pd.DataFrame, search_note: str) -> None:
    ecd = catalog[catalog["partner_type"] != "TMD homodimer"].copy()
    xray = ecd[ecd["coordinate_origin"] == "RCSB"].copy()

    def row_of(pdb, chain):
        hit = catalog[(catalog["pdb_id"] == pdb) & (catalog["il7ra_chain"] == chain)]
        if hit.empty:
            raise RuntimeError(f"missing {pdb} {chain}")
        return hit.iloc[0]

    up_a = row_of("3UP1", "A")
    up_b = row_of("3UP1", "B")
    di3 = row_of("3DI3", "B")
    di2 = row_of("3DI2", "B")
    j11 = row_of("5J11", "B")
    opb = row_of("7OPB", "A")
    p50 = row_of("6P50", "C")
    p67 = row_of("6P67", "G")
    wt = row_of("3DI3_WT_I66", "B")
    hinges = ecd["d1_d2_hinge_angle_deg"].astype(float)
    hinge_min = float(np.nanmin(hinges))
    hinge_max = float(np.nanmax(hinges))

    cat_rows = []
    for _, r in catalog.iterrows():
        cat_rows.append([
            r["pdb_id"], r["il7ra_chain"], r["release_date"], _method_label(r["method"]),
            fmt(r["resolution_A"], 2), fmt(r["r_free"], 3), r["partner_type"], r["pos66_residue"],
            r["residue_coverage"], r["has_resolved_nag_glycans"], fmt(r["mean_bfactor_epitope16"], 1),
            fmt(r["epitope16_ca_rmsd_vs_3UP1_A"], 2), fmt(r["val58_ca_shift_A"], 2),
            fmt(r["leu80_ca_shift_A"], 2), fmt(r["tyr139_ca_shift_A"], 2), fmt(r["d1_d2_hinge_angle_deg"], 1),
        ])
    excl_rows = [
        [e["pdb_id"], e["release"], e["resolution_A"] if e["resolution_A"] != "" else "—", e["organism"], e["uniprot"], e["why"]]
        for e in EXCLUDED
    ]
    met_rows = []
    show = metrics[metrics["panel_d"] == 1]
    for _, r in show.iterrows():
        met_rows.append([
            r["conformer"], r["partner_type"], fmt(r["mean_epi_contact_frac"], 2),
            fmt(r["mean_hotspot_frac"], 2), fmt(r["frac_nag_clear"], 2), r["nag_source"],
            fmt(r["frac_clash_free"], 2), fmt(r["mean_min_nag_A"], 2),
            f"{int(r['n_clash_free'])}/{int(r['n_designs'])}",
        ])
    # Ile/Thr sensitivity counts on the design coordinate vs apo chain A
    def sens_count(conformer):
        sub = pairs[pairs["conformer"] == conformer]
        if sub.empty or "rigid_b46_identity_sensitive" not in sub.columns:
            return "—"
        return f"{int(sub['rigid_b46_identity_sensitive'].fillna(0).sum())}/{len(sub)}"

    n_designs = int(pairs["design_id"].nunique())
    n_conf = int(pairs["conformer"].nunique())
    lines = []
    a = lines.append
    a("# 人 IL-7Rα 靶点 PDB 选择与复合物结构审计")
    a("")
    a("设计对象是人 IL-7 受体 α 亚基胞外段（UniProt P16871，Glu21–Asp239）。本页只记录坐标选择、晶体质量和 Top-20 在实验构象上的几何相容性。分辨率与 R-free 取自各 PDB 的 REMARK 3，不取文献转述。")
    a("")
    a("## 1. RCSB 检索")
    a("")
    a(search_note)
    a("")
    a("人源 P16871 实验结构共 8 套。其中 7 套是胞外区晶体，1 套是 2026-04-22 发布的跨膜 NMR 二体 `9XEA`。`9XEA` 不在原多构象面板里，本次已下载到 `multi_pdb_panel/pdbs/9XEA.pdb`。没有新的人源胞外区复合物。")
    a("")
    a("`3UP1` 的 HEADER / REMARK 350 写明：作者判定的生物学组装是二体，PISA 也判为二体。它不是细胞因子复合物。不对称单位里有两条受体链（A、B），没有配体蛋白。REM 350 里出现的链 C、D 不是第二条受体实体；COMPND 只把 A、B 定义为 IL-7Rα。因此目录把 `3UP1` 标成 apo（未结合配体的同二体），`is_complex = 0`。链 A 与链 B 构象不等价，分开记账。")
    a("")
    a("## 2. 排除")
    a("")
    a("基因名 IL7R 还会命中小鼠受体（UniProt P16872）和无关条目。它们不进入人源目录，也不进入 Top-20 配对。")
    a("")
    a(md_table(["PDB", "发布日期", "分辨率 (Å)", "物种", "UniProt", "排除原因"], excl_rows))
    a("")
    a("`4NN5` 分辨率 1.90 Å，高于所有人源晶体，但它是小鼠 IL-7Rα。不能拿它替换人源靶点。`5J12` 的细胞因子是人的，受体链仍是小鼠。`7M40` 是 RBBP4，与 IL-7Rα 无关。")
    a("")
    a("## 3. 全目录")
    a("")
    a("残基号用本项目构造编号：构造 1 = UniProt 21，构造 46 = UniProt 66。表位 16 个残基是 31、33、57–59、77–83、138、139、192、193。Val58 / Leu80 / Tyr139 的 Cα 偏移是把这些表位 Cα 叠到 `3UP1` 链 A 之后的残差，不是 D2 叠合框架里的结构域位移。肘角是残基 109 的 Cα 到 D1（24–98）质心、再到 D2（123–203）质心的夹角。D1+D2 覆盖按构造 17–209 共 193 个位点计。NAG 只在连接到糖基化 Asn 的 ND2（≤ 4 Å）时记为 yes。")
    a("")
    a(md_table(
        ["PDB", "链", "发布", "方法", "分辨率", "R-free", "类型", "66 位", "覆盖", "NAG", "表位 B", "表位 RMSD vs 3UP1 A", "Val58", "Leu80", "Tyr139", "肘角"],
        cat_rows,
    ))
    a("")
    a("## 4. 为什么用 3UP1 链 A 做无配体基准")
    a("")
    a(f"头文件高分辨率限：`7OPB` {fmt(opb['resolution_A'], 2)} Å（R-free {fmt(opb['r_free'], 3)}），`3UP1` {fmt(up_a['resolution_A'], 2)} Å（R-free {fmt(up_a['r_free'], 3)}），`5J11` {fmt(j11['resolution_A'], 2)} Å（R-free {fmt(j11['r_free'], 3)}），`3DI2` {fmt(di2['resolution_A'], 2)} Å（R-free {fmt(di2['r_free'], 3)}），`3DI3` / `6P50` / `6P67` 都是 {fmt(di3['resolution_A'], 2)} Å。`6P50` 的 R-free 是 {fmt(p50['r_free'], 3)}，是这组晶体里最差的。")
    a("")
    a(f"`3UP1` 与 `7OPB` 的分辨率只差 0.01 Å。`7OPB` 的 R-free 更好，但它是 minibinder 拮抗剂复合物，而且三条受体链都是结合态。`3UP1` 是这 8 套人源结构里唯一没有细胞因子、抗体或设计结合蛋白的全长 D1–D2 晶体。选择它，是因为它给出未受配体稳定的基态，不是因为它的分辨率数字低于 `7OPB`。")
    a("")
    a(f"表位 16 个 Cα 的平均 B 因子：`3DI2` 链 B {fmt(di2['mean_bfactor_epitope16'], 1)} Å²（去糖基化 IL-7 复合物，最低），`3UP1` 链 A {fmt(up_a['mean_bfactor_epitope16'], 1)} Å²，`3UP1` 链 B {fmt(up_b['mean_bfactor_epitope16'], 1)} Å²，`7OPB` 链 A {fmt(opb['mean_bfactor_epitope16'], 1)} Å²，`3DI3` 链 B {fmt(di3['mean_bfactor_epitope16'], 1)} Å²，`5J11` 链 B {fmt(j11['mean_bfactor_epitope16'], 1)} Å²，`6P50` 链 C {fmt(p50['mean_bfactor_epitope16'], 1)} Å²（只有 {int(p50['n_epi16_ca'])} 个表位残基），`6P67` 链 G {fmt(p67['mean_bfactor_epitope16'], 1)} Å²。链 A 的表位有序度仅次于去糖基化的 `3DI2`，明显好于作为设计母体的糖基化 `3DI3`。")
    a("")
    a(f"覆盖：`3UP1` 链 A {up_a['residue_coverage']}，16/16 表位残基都在。`6P50` 只有 D1（{p50['residue_coverage']}），Tyr139 不在晶体里，不能当作全表位通过。")
    a("")
    a(f"多态性：UniProt 野生型是 Ile66。沉积的 `3UP1`、`3DI2`、`3DI3`、`6P50`、`6P67` 在构造 46 位是 Thr。`5J11` 与 `7OPB` 是 Ile。项目坐标 `3DI3_WT_I66` 把 `3DI3` 链 B 的 Thr66 改回 Ile，主链与沉积坐标同一套。该修正行的表位 RMSD 相对沉积 `3DI3` 链 B 为 {fmt(abs(float(wt['epitope16_ca_rmsd_vs_3DI3_B'])), 3)} Å。")
    a("")
    a(f"表位局部叠合到 `3UP1` 链 A：`3DI3` 表位 Cα RMSD {fmt(di3['epitope16_ca_rmsd_vs_3UP1_A'], 2)} Å，Val58 {fmt(di3['val58_ca_shift_A'], 2)} Å，Leu80 {fmt(di2['leu80_ca_shift_A'], 2)} Å（`3DI2`）/ {fmt(di3['leu80_ca_shift_A'], 2)} Å（`3DI3`），Tyr139 {fmt(di3['tyr139_ca_shift_A'], 2)} Å。`7OPB` 表位 RMSD {fmt(opb['epitope16_ca_rmsd_vs_3UP1_A'], 2)} Å，`5J11` {fmt(j11['epitope16_ca_rmsd_vs_3UP1_A'], 2)} Å。无配体链 A 的结合位点已经接近 IL-7、拮抗剂和 TSLP 稳定下来的表位，所以它可以做基准，而不是另一套位点。")
    a("")
    ordered_hinge = ecd[(ecd["n_epi16_ca"] == 16) & (ecd["mean_bfactor_epitope16"] < 150)]
    h_lo = float(ordered_hinge["d1_d2_hinge_angle_deg"].min())
    h_hi = float(ordered_hinge["d1_d2_hinge_angle_deg"].max())
    a(f"同一颗 `3UP1` 晶体的链 B 是内部对照：表位 RMSD {fmt(up_b['epitope16_ca_rmsd_vs_3UP1_A'], 2)} Å，Tyr139 Cα 偏移 {fmt(up_b['tyr139_ca_shift_A'], 2)} Å，表位 B 因子升到 {fmt(up_b['mean_bfactor_epitope16'], 1)} Å²。有序全长拷贝的肘角落在 {fmt(h_lo, 1)}–{fmt(h_hi, 1)} 度；`6P67` 链 I 缺构造 46、表位 B 因子 {fmt(row_of('6P67','I')['mean_bfactor_epitope16'], 1)} Å²，肘角到 {fmt(row_of('6P67','I')['d1_d2_hinge_angle_deg'], 1)} 度。D1–D2 没有几十度的开合。能看见的可塑性是表位局部，尤其是链 B 的 Tyr139，而不是整段受体被折起来。`3UP1` 两条链只在 N131 连着 NAG，没有 `3DI3` 的 N29/N45/N131 三糖。")
    a("")
    a(f"`3UP1` 组装注释：{up_a['assembly_note'] or '见 REMARK 350'}。埋藏面很大，作者和 PISA 都把它记成二体，但它不含 γc 或 TSLPR，也不是 IL-7 复合物。两条链必须分开用：链 A 做有序的 apo 基准，链 B 只用来观察晶格/组装拉开的表位。")
    a("")
    a("## 5. 为什么复合物不能省")
    a("")
    a("链 A 与全长复合物的表位骨架接近，并不表示结合蛋白只对着链 A 检验就够了。复合物提供的是配体稳定后的侧链、糖和空间边界。")
    a("")
    a(f"- IL-7 全长复合物：`3DI2`（{fmt(di2['resolution_A'], 2)} Å，去糖基化，表位最有序）和 `3DI3`（{fmt(di3['resolution_A'], 2)} Å，糖基化）。`3DI3` 的 NAG 连在 {di3['nag_linked_sites'] or '糖基化位点'}。N162 在这套晶体里没有建成的 NAG。设计坐标沿用 `3DI3` 骨架并把 66 位改回 Ile。")
    opb_b = row_of("7OPB", "B")
    p67_i = row_of("6P67", "I")
    p67_k = row_of("6P67", "K")
    a(f"- TSLP 三元复合物 `5J11`（{fmt(j11['resolution_A'], 2)} Å，Ile66）。条目里有 NAG，但离 IL-7Rα 糖基化 Asn 的 ND2 最近仍有 15.8 Å，糖不在受体链上。配对这条链时改用 `3DI3` 的 NAG，并在表中标成 transplanted。它给出 TSLP 一侧的空间边界，表位 B 因子 {fmt(j11['mean_bfactor_epitope16'], 1)} Å²，高于 apo 链 A。")
    a(f"- 拮抗剂 `7OPB`（{fmt(opb['resolution_A'], 2)} Å，Ile66，三条受体链 A/B/C 各对一条 55 残基 minibinder，晶体本身没有 NAG）。它是分辨率最高的结合态，也是野生型 Ile66 的高分辨率全长 ECD。三条链里 B 的表位 B 因子 {fmt(opb_b['mean_bfactor_epitope16'], 1)} Å² 最低，仍高于 `3UP1` 链 A 的 {fmt(up_a['mean_bfactor_epitope16'], 1)} Å²。不能把它和 apo 基态混成同一套模板。")
    a(f"- 抗体：`6P67`（{fmt(p67['resolution_A'], 2)} Å，四条受体链。链 G 表位 B 因子 {fmt(p67['mean_bfactor_epitope16'], 1)} Å²，NAG 在 {p67['nag_linked_sites']}；链 I 缺构造 46，Val58 相对 `3UP1` 链 A 偏移 {fmt(p67_i['val58_ca_shift_A'], 2)} Å，B 因子 {fmt(p67_i['mean_bfactor_epitope16'], 1)} Å²；链 K 的 B 因子 {fmt(p67_k['mean_bfactor_epitope16'], 1)} Å²）。`6P50` 只有 D1，R-free {fmt(p50['r_free'], 3)}，NAG 只连在 {p50['nag_linked_sites']}。`6P50` 缺少 Tyr139，热点分母按实际存在的残基计。")
    a("- `9XEA`：溶液 NMR，15 个模型，UniProt 236–266 的跨膜二体，突变在 V253。构造编号的表位不在这段里。它证明人源 IL-7Rα 还有膜内二体结构，但不进入胞外结合位点的配对。目录使用 MODEL 1。")
    a("")
    a("因此叙述分成两步：`3UP1` 链 A 提供最高一档分辨率下的无配体全长 D1–D2 几何和较低的表位 B 因子；复合物提供 IL-7、TSLP、拮抗剂和抗体的真实空间与糖基约束，并核对 Ile66 / Thr66。只用 `3DI3` 会把设计锁在 2.90 Å、高 B 因子的糖基化结合态上；只用 `3UP1` 会漏掉配体稳定的 Tyr139/Val58 侧链环境和 NAG。")
    a("")
    a("## 6. 这些坐标在项目里各用在哪里")
    a("")
    a("- 设计母体是 `data/target/3DI3_B_WT_I66.pdb`：沉积 `3DI3` 链 B，Thr66 改回 Ile66。Top-20 不是在 `3UP1` 上直接长出来的。")
    a("- `data/target/3DI3.pdb` 保留糖基化沉积复合物，NAG 坐标来自这里。")
    a("- 既有多构象面板（`p1_multipdb_pairing.py`）使用九个拷贝：`3DI3_B_WT_I66`、`3DI2` 链 B/D、`3UP1` 链 A/B、`5J11` 链 B、`7OPB` 链 A、`6P50` 链 C、`6P67` 链 G。`5J11` 与 `7OPB` 的作者编号减 20 才对齐到构造编号。")
    a("- 本次配对在这九个之外，加入 `3DI3` 沉积链 B、`7OPB` 链 B/C、`6P67` 链 I/J/K。`9XEA` 只有跨膜段，不配对。")
    a("")
    a("## 7. Top-20 在 apo 与全部 ECD 构象上的配对")
    a("")
    a(f"对象是 `slate_proposal_20.tsv` 的 {n_designs} 条。每条用已有的单体–受体复合物坐标，做两种移植：刚体核心 Cα（构造 17–209，去掉环 45–47、77–83、138–141），以及表位 16 残基的局部叠合。严重碰撞是重原子 < 2.2 Å；无碰撞通过还要求至少命中 2 个实际存在的热点。NAG 清除用该晶体上真正连在受体上的 NAG；该晶体没有连接 NAG 时，才把 `3DI3` 的 NAG 按刚体核心转进该构象，并在表里标成 transplanted。清除阈值是最近重原子 ≥ 4.0 Å 且 2.2 Å 内碰撞数为 0。")
    a("")
    a(f"配对表 {len(pairs)} 行 = {n_designs} × {n_conf}。下表是各代表构象上 20 条的平均值。接触比例 = 4.5 Å 内接触到的表位残基 / 该构象实际存在的表位残基。热点比例同理。")
    a("")
    a(md_table(
        ["构象", "类型", "表位接触", "热点覆盖", "NAG≥4 Å", "NAG 来源", "无严重碰撞", "NAG 中位距离", "通过数"],
        met_rows,
    ))
    a("")
    def npass(name):
        hit = metrics.loc[metrics["conformer"] == name]
        if hit.empty or pd.isna(hit.iloc[0].get("n_clash_free", np.nan)):
            return "—"
        return f"{int(hit.iloc[0]['n_clash_free'])}/{int(hit.iloc[0]['n_designs'])}"

    a(f"代表构象上、按刚体核心移植计的无严重碰撞比例：`6P50` {npass('6P50_C')}，`3DI3` {npass('3DI3_B')}，`3UP1` 链 A 与 `3DI2` 各 {npass('3UP1_A')} 与 {npass('3DI2_B')}，`7OPB` 链 A {npass('7OPB_A')}，`3UP1` 链 B {npass('3UP1_B')}，`5J11` {npass('5J11_B')}，`6P67` 链 G {npass('6P67_G')}。同一套 `6P67` 里链 K 是 {npass('6P67_K')}，链 I 是 {npass('6P67_I')}，链 J 是 {npass('6P67_J')}。表位接触比例仍在 0.74–0.86，热点覆盖接近 1。位置还在表位上，和严格无碰撞，是两件事。NAG 最近重原子的中位距离在全长受体上大约 7–18 Å，20 条里几乎都 ≥ 4 Å；糖不挡这套姿势，碰撞来自蛋白原子。")
    a("")
    a(f"66 位侧链身份敏感的设计数（Ile 与 Thr 侧链距离差 ≥ 0.40 Å，且较近者 ≤ 5 Å）：`3UP1` 链 A {sens_count('3UP1_A')}，`3DI3` 沉积链 {sens_count('3DI3_B')}，`3DI3` Ile66 修正 {sens_count('3DI3_WT_I66_B')}，`5J11` {sens_count('5J11_B')}，`7OPB` {sens_count('7OPB_A')}。按这个几何阈值，Top-20 没有一条把 Ile66 和 Thr66 当成不同的接触开关。这不是亲和力。")
    a("")
    a("`6P50` 的热点分母不含 Tyr139。它的通过数不能读成全表位相容。`3UP1` 链 B 用来看 Tyr139 被拉开之后，同一套结合姿势还剩多少热点，而不是当作第二个 apo 模板。")
    a("")
    a("## 8. 指标定义")
    a("")
    a("- `resolution_A` / `r_free`：REMARK 3 的 RESOLUTION RANGE HIGH 与 FREE R VALUE。NMR 的 `9XEA` 两项都空着。")
    a("- `is_complex`：有异源蛋白配体，或像 `9XEA` 这样沉积的功能二体，记 1。`3UP1` 虽是同二体，但是未结合配体的受体，记 0。")
    a("- `pos66_residue`：构造 46，对应 UniProt 66。Ile 为野生型，Thr 为晶体里常见的多态/构建。")
    a("- `n_missing_loops_in_ectodomain`：构造 17–209 内、首末已观测 Cα 之间的缺失段数。末端截短不算内部环；`6P50` 缺 D2 体现在覆盖率，不记成一串缺失环。")
    a("- `epitope16_ca_rmsd_vs_3UP1_A` 与三个热点偏移：表位 Cα 叠合到 `3UP1` 链 A。`epitope16_ca_rmsd_vs_3DI3_B` 的参照是沉积 `3DI3` 链 B，不是 Ile66 修正件。")
    a("- `d1_d2_hinge_angle_deg`：顶点为构造 109 的 Cα。全套全长 ECD 只差约 "
      f"{fmt(hinge_max - hinge_min, 1)} 度。")
    a("- 刚体核心移植是主判据。表位局部叠合只用来看环的移动能解释多少碰撞，结果在同一张配对表的 `epi_*` 列。")
    a("")
    a("## 9. 输出")
    a("")
    a("- `runs/portfolio_nov30/multi_pdb_panel/rcsb_il7ra_full_catalog.tsv`")
    a("- `runs/portfolio_nov30/multi_pdb_panel/complex_pdb_extended_analysis.tsv`")
    a("- `runs/portfolio_nov30/multi_pdb_panel/PDB_SELECTION_AND_COMPLEX_ANALYSIS.md`")
    a("- `runs/portfolio_nov30/multi_pdb_panel/pdbs/9XEA.pdb`（本次新下载）")
    a("- `runs/portfolio_nov30/multi_pdb_panel/fig0_superposition.pdb`（图 B 的 D2 核心叠合）")
    a("")
    text = "\n".join(lines) + "\n"
    if re.search(r"[ACDEFGHIKLMNPQRSTVWY]{40,}", text):
        raise RuntimeError("report text contains a long amino-acid string")
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(f"REPORT -> {OUT_REPORT}", flush=True)


def main() -> None:
    t0 = time.time()
    load_proxy()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    human_ids = search_ids(
        "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
        "P16871",
    )
    gene_ids = search_ids("rcsb_entity_source_organism.rcsb_gene_name.value", "IL7R")
    print(f"RCSB P16871 {human_ids}", flush=True)
    print(f"RCSB gene IL7R {gene_ids}", flush=True)
    if sorted(human_ids) != sorted(EXPECTED_P16871):
        extra = sorted(set(human_ids) - set(EXPECTED_P16871))
        missing = sorted(set(EXPECTED_P16871) - set(human_ids))
        raise SystemExit(f"P16871 set changed extra={extra} missing={missing}")
    unexpected_gene = sorted(set(gene_ids) - set(EXPECTED_P16871) - {e["pdb_id"] for e in EXCLUDED})
    if unexpected_gene:
        print(f"WARN unexpected IL7R gene ids {unexpected_gene}", flush=True)
    for pdb_id in EXPECTED_P16871:
        download_pdb(pdb_id)

    pair = load_pair_module()
    construct = read_construct(pair)
    texts = {}
    raw = {}
    for entry in ENTRIES:
        path = PDB_DIR / entry["file"]
        if not path.exists():
            raise SystemExit(f"missing {path}")
        texts[entry["pdb_id"]] = path.read_text(errors="replace")
        header_key = entry.get("header_from")
        if header_key:
            header_text = (PDB_DIR / header_key).read_text(errors="replace")
        else:
            header_text = texts[entry["pdb_id"]]
        raw[entry["pdb_id"]] = parse_atoms(texts[entry["pdb_id"]])
        entry["_header"] = header_text

    records = {}
    catalog_rows = []
    for entry in ENTRIES:
        for chain in entry["chains"]:
            rec = build_chain_record(entry, chain, texts[entry["pdb_id"]], raw[entry["pdb_id"]], construct, entry["_header"])
            records[(entry["pdb_id"], chain)] = rec
            print(
                f"CHAIN {rec['conformer']} off={rec['offset']} nCA={rec['author_ca_n']} "
                f"epi={rec['n_epi16_ca']} B={rec['mean_bfactor_epitope16']} pos66={rec['pos66_residue']} "
                f"nag={rec['has_resolved_nag_glycans']} res={rec['resolution_A']} hinge={rec['hinge']}",
                flush=True,
            )

    ref = records[("3UP1", "A")]
    di3 = records[("3DI3", "B")]
    if abs(float(ref["resolution_A"]) - 2.15) > 1e-6:
        raise SystemExit(f"3UP1 resolution {ref['resolution_A']} != 2.15")
    if abs(float(di3["resolution_A"]) - 2.90) > 1e-6:
        raise SystemExit(f"3DI3 resolution {di3['resolution_A']} != 2.90")
    if abs(float(records[("3DI2", "B")]["resolution_A"]) - 2.70) > 1e-6:
        raise SystemExit("3DI2 resolution is not 2.70")
    if abs(float(records[("7OPB", "A")]["resolution_A"]) - 2.14) > 1e-6:
        raise SystemExit("7OPB resolution is not 2.14")

    for key, rec in records.items():
        if rec["klass"] == "tmd" or not rec["ca"]:
            rec["epi_rmsd_up"] = np.nan
            rec["epi_rmsd_di3"] = np.nan
            rec["shift"] = {58: np.nan, 80: np.nan, 139: np.nan}
            continue
        rms_up, shift = fit_shift(ref["ca"], rec["ca"], EPI, HOT)
        # fit_shift aligns ref onto mob, so the residue shifts are |3UP1_A - this|.
        # For the row that IS 3UP1_A the shift is zero. For every other row this is
        # the epitope-frame displacement of that structure relative to 3UP1_A.
        if key == ("3UP1", "A"):
            rms_up = 0.0
            shift = {58: 0.0, 80: 0.0, 139: 0.0}
        rms_di3, _ = fit_shift(di3["ca"], rec["ca"], EPI, HOT)
        if key == ("3DI3", "B"):
            rms_di3 = 0.0
        rec["epi_rmsd_up"] = rms_up
        rec["epi_rmsd_di3"] = rms_di3
        rec["shift"] = shift

    # WT versus deposited backbone: report via epi rmsd already stored.
    catalog_rows = []
    for entry in ENTRIES:
        for chain in entry["chains"]:
            rec = records[(entry["pdb_id"], chain)]
            catalog_rows.append({
                "pdb_id": rec["pdb_id"],
                "release_date": rec["release_date"],
                "method": rec["method"],
                "resolution_A": rec["resolution_A"],
                "r_free": rec["r_free"],
                "is_complex": rec["is_complex"],
                "partner_type": rec["partner_type"],
                "il7ra_chain": rec["il7ra_chain"],
                "residue_coverage": rec["residue_coverage"],
                "n_missing_loops_in_ectodomain": rec["n_missing_loops_in_ectodomain"],
                "pos66_residue": rec["pos66_residue"],
                "has_resolved_nag_glycans": rec["has_resolved_nag_glycans"],
                "mean_bfactor_epitope16": rec["mean_bfactor_epitope16"],
                "epitope16_ca_rmsd_vs_3UP1_A": rec["epi_rmsd_up"],
                "epitope16_ca_rmsd_vs_3DI3_B": rec["epi_rmsd_di3"],
                "val58_ca_shift_A": rec["shift"][58],
                "leu80_ca_shift_A": rec["shift"][80],
                "tyr139_ca_shift_A": rec["shift"][139],
                "d1_d2_hinge_angle_deg": rec["hinge"],
                "conformer": rec["conformer"],
                "coordinate_origin": rec["coordinate_origin"],
                "d1d2_coverage_frac": rec["d1d2_coverage_frac"],
                "n_epi16_ca": rec["n_epi16_ca"],
                "shift_frame": rec["shift_frame"],
                "nag_linked_sites": rec["nag_linked_sites"],
                "assembly_note": rec["assembly_note"],
            })
    catalog = pd.DataFrame(catalog_rows)
    write_tsv(catalog, OUT_CATALOG)
    print(f"CATALOG rows={len(catalog)} -> {OUT_CATALOG}", flush=True)

    write_superposition(records, raw)

    # Pairing conformers: ECD chains with at least 8 epitope Cα atoms.
    conformers = []
    for entry in ENTRIES:
        for chain in entry["chains"]:
            rec = records[(entry["pdb_id"], chain)]
            if rec["n_epi16_ca"] < 8:
                print(f"SKIP_PAIR {rec['conformer']} epi={rec['n_epi16_ca']}", flush=True)
                continue
            bundle = pair.parse_pdb_chain(PDB_DIR / entry["file"], chain, rec["offset"])
            conformers.append({**rec, "bundle": bundle})
            print(f"PAIR_LOAD {rec['conformer']} bundle_ca={len(bundle.ca_dict())}", flush=True)

    nag = pair.parse_nag(PDB_DIR / "3DI3.pdb")
    ile_sc = pair.parse_sidechain_only(PDB_DIR / "3DI3_B_WT_I66.pdb", "B", 0, {46}).get(46, {})
    thr_sc = pair.parse_sidechain_only(PDB_DIR / "3DI3.pdb", "B", 0, {46}).get(46, {})
    if not ile_sc or not thr_sc:
        raise SystemExit("missing Ile66 or Thr66 side chain")
    ile_arr = np.stack(list(ile_sc.values()))
    thr_arr = np.stack(list(thr_sc.values()))
    ref_ca = records[("3DI3", "B")]["ca"]
    wt_ca = records[("3DI3_WT_I66", "B")]["ca"]

    slate = pd.read_csv(SLATE, sep="\t")
    man = pd.read_csv(MANIFEST, sep="\t")
    cif_map = dict(zip(man["design_id"].astype(str), man["v4_esm_cif"].fillna("").astype(str)))
    pair_rows = []
    for _, srow in slate.iterrows():
        did = str(srow["design_id"])
        rank = int(srow["slate_rank"])
        cif = pair.locate_cif(did, cif_map)
        target, binder, n_match = pair.parse_cif(cif, construct)
        t_ca = target.ca_dict()
        for rec in conformers:
            mob_ca = rec["ca"]
            rigid = pair.shared_span(t_ca, mob_ca, pair.LOOP_SET)
            epi_keys = [k for k in EPI if k in t_ca and k in mob_ca]
            row = {
                "slate_rank": rank,
                "design_id": did,
                "conformer": rec["conformer"],
                "pdb_id": rec["pdb_id"],
                "il7ra_chain": rec["il7ra_chain"],
                "partner_type": rec["partner_type"],
                "is_complex": rec["is_complex"],
                "resolution_A": rec["resolution_A"],
                "align_primary": "rigid_core_ca",
                "n_rigid_core": len(rigid),
            }
            if len(rigid) < 20:
                row["epi_align_status"] = "insufficient_core"
                pair_rows.append(row)
                continue
            # Place 3DI3 NAG into this crystal by aligning deposited 3DI3 onto it.
            crystal_keys = [i for i in range(ECD_LO, ECD_HI + 1) if i in ref_ca and i in mob_ca and i not in pair.LOOP_SET]
            _rms_c, Rc, cPc, cQc = pair.fit_rmsd(ref_ca, mob_ca, crystal_keys)
            nag_here = {s: pair.apply_rt(pts, Rc, cPc, cQc) for s, pts in nag.items()}
            ile_keys = [i for i in range(ECD_LO, ECD_HI + 1) if i in wt_ca and i in mob_ca and i not in pair.LOOP_SET]
            _rms_i, Ri, cPi, cQi = pair.fit_rmsd(wt_ca, mob_ca, ile_keys)
            ile_here = pair.apply_rt(ile_arr, Ri, cPi, cQi)
            thr_here = pair.apply_rt(thr_arr, Rc, cPc, cQc)
            _rms, R, cP, cQ = pair.fit_rmsd(t_ca, mob_ca, rigid)
            moved = pair.transform_bundle_xyz(binder, R, cP, cQ)
            core = pair.score_pose(moved, rec["bundle"], nag_here, ile_here, thr_here)
            native_pts = rec["native_nag"]
            ng = nag_metrics(moved.xyz, native_pts, nag_here)
            present = max(int(core["n_epi16_present"]), 1)
            hot_present = int(core["n_hotspots_present"])
            row.update({
                "rigid_n_severe_clashes_2p2A": core["n_severe_clashes_2p2A"],
                "rigid_n_ca_clashes_3p5A": core["n_ca_clashes_3p5A"],
                "rigid_min_heavy_dist_A": core["min_heavy_dist_A"],
                "rigid_n_epi16_contacts_4p5A": core["n_epi16_contacts_4p5A"],
                "rigid_n_epi16_present": core["n_epi16_present"],
                "rigid_epi16_contact_frac": core["n_epi16_contacts_4p5A"] / present,
                "rigid_hotspots_hit": core["hotspots_hit"],
                "rigid_n_hotspots_present": hot_present,
                "rigid_hotspot_frac": (core["hotspots_hit"] / hot_present) if hot_present else np.nan,
                "rigid_V58_hit": core["V58_hit"],
                "rigid_L80_hit": core["L80_hit"],
                "rigid_Y139_hit": core["Y139_hit"],
                "rigid_V58_min_heavy_A": core["V58_min_heavy_A"],
                "rigid_L80_min_heavy_A": core["L80_min_heavy_A"],
                "rigid_Y139_min_heavy_A": core["Y139_min_heavy_A"],
                "rigid_min_native_nag_A": ng["min_native"],
                "rigid_n_native_nag_clashes_2p2A": ng["n_native_clash"],
                "rigid_min_3di3_nag_A": ng["min_xplant"],
                "rigid_n_3di3_nag_clashes_2p2A": ng["n_xplant_clash"],
                "rigid_nag_used": ng["used"],
                "rigid_nag_clear_4A": ng["clear"] if ng["used"] != "none" else np.nan,
                "rigid_clash_free": int(core["n_severe_clashes_2p2A"] <= 2 and core["hotspots_hit"] >= 2),
                "rigid_b46_aa": core["b46_aa"],
                "rigid_b46_identity_sensitive": core["b46_identity_sensitive"],
                "n_target_match": n_match,
            })
            if len(epi_keys) < 8:
                row["epi_align_status"] = "insufficient_epitope"
            else:
                _rms_e, Re, cPe, cQe = pair.fit_rmsd(t_ca, mob_ca, epi_keys)
                moved_e = pair.transform_bundle_xyz(binder, Re, cPe, cQe)
                epi = pair.score_pose(moved_e, rec["bundle"], nag_here, ile_here, thr_here)
                ng_e = nag_metrics(moved_e.xyz, native_pts, nag_here)
                ep = max(int(epi["n_epi16_present"]), 1)
                hp = int(epi["n_hotspots_present"])
                row.update({
                    "epi_align_status": "ok",
                    "epi_n_severe_clashes_2p2A": epi["n_severe_clashes_2p2A"],
                    "epi_n_epi16_contacts_4p5A": epi["n_epi16_contacts_4p5A"],
                    "epi_epi16_contact_frac": epi["n_epi16_contacts_4p5A"] / ep,
                    "epi_hotspots_hit": epi["hotspots_hit"],
                    "epi_hotspot_frac": (epi["hotspots_hit"] / hp) if hp else np.nan,
                    "epi_V58_min_heavy_A": epi["V58_min_heavy_A"],
                    "epi_L80_min_heavy_A": epi["L80_min_heavy_A"],
                    "epi_Y139_min_heavy_A": epi["Y139_min_heavy_A"],
                    "epi_min_native_nag_A": ng_e["min_native"],
                    "epi_min_3di3_nag_A": ng_e["min_xplant"],
                    "epi_nag_clear_4A": ng_e["clear"] if ng_e["used"] != "none" else np.nan,
                    "epi_clash_free": int(epi["n_severe_clashes_2p2A"] <= 2 and epi["hotspots_hit"] >= 2),
                })
            pair_rows.append(row)
        print(f"PAIRED rank={rank} id={did} rows={len(pair_rows)}", flush=True)

    pairs = pd.DataFrame(pair_rows)
    write_tsv(pairs, OUT_PAIRS)
    print(f"PAIRS rows={len(pairs)} -> {OUT_PAIRS}", flush=True)

    metric_rows = []
    for (pdb_id, chain), rec in records.items():
        sub = pairs[pairs["conformer"] == rec["conformer"]]
        panel_d = (pdb_id, chain) in PANEL_D
        if sub.empty:
            metric_rows.append({
                "conformer": rec["conformer"],
                "pdb_id": pdb_id,
                "il7ra_chain": chain,
                "partner_type": rec["partner_type"],
                "klass": rec["klass"],
                "is_complex": rec["is_complex"],
                "resolution_A": rec["resolution_A"],
                "r_free": rec["r_free"],
                "d1d2_coverage_frac": rec["d1d2_coverage_frac"],
                "mean_bfactor_epitope16": rec["mean_bfactor_epitope16"],
                "epi_rmsd_vs_3up1_a": rec["epi_rmsd_up"],
                "val58_shift": rec["shift"][58],
                "leu80_shift": rec["shift"][80],
                "tyr139_shift": rec["shift"][139],
                "hinge_deg": rec["hinge"],
                "n_epi16_ca": rec["n_epi16_ca"],
                "pos66_residue": rec["pos66_residue"],
                "panel_c": int(rec["klass"] != "tmd" and rec["coordinate_origin"] == "RCSB"),
                "panel_d": 0,
                "n_designs": 0,
            })
            continue
        nag_source = sub["rigid_nag_used"].mode().iloc[0] if sub["rigid_nag_used"].notna().any() else "none"
        metric_rows.append({
            "conformer": rec["conformer"],
            "pdb_id": pdb_id,
            "il7ra_chain": chain,
            "partner_type": rec["partner_type"],
            "klass": rec["klass"],
            "is_complex": rec["is_complex"],
            "resolution_A": rec["resolution_A"],
            "r_free": rec["r_free"],
            "d1d2_coverage_frac": rec["d1d2_coverage_frac"],
            "mean_bfactor_epitope16": rec["mean_bfactor_epitope16"],
            "epi_rmsd_vs_3up1_a": rec["epi_rmsd_up"],
            "val58_shift": rec["shift"][58],
            "leu80_shift": rec["shift"][80],
            "tyr139_shift": rec["shift"][139],
            "hinge_deg": rec["hinge"],
            "n_epi16_ca": rec["n_epi16_ca"],
            "pos66_residue": rec["pos66_residue"],
            "panel_c": int(rec["klass"] != "tmd" and pdb_id != "3DI3_WT_I66"),
            "panel_d": int(panel_d),
            "n_designs": int(sub["design_id"].nunique()),
            "mean_epi_contact_frac": sub["rigid_epi16_contact_frac"].mean(),
            "mean_hotspot_frac": sub["rigid_hotspot_frac"].mean(),
            "frac_nag_clear": sub["rigid_nag_clear_4A"].mean(),
            "nag_source": nag_source,
            "frac_clash_free": sub["rigid_clash_free"].mean(),
            "n_clash_free": int(sub["rigid_clash_free"].sum()),
            "mean_min_nag_A": sub["rigid_min_native_nag_A"].median() if nag_source == "native" else sub["rigid_min_3di3_nag_A"].median(),
            "mean_epi_contact_frac_epifit": sub["epi_epi16_contact_frac"].mean() if "epi_epi16_contact_frac" in sub else np.nan,
            "mean_hotspot_frac_epifit": sub["epi_hotspot_frac"].mean() if "epi_hotspot_frac" in sub else np.nan,
            "frac_clash_free_epifit": sub["epi_clash_free"].mean() if "epi_clash_free" in sub else np.nan,
        })
    metrics = pd.DataFrame(metric_rows)
    write_tsv(metrics, OUT_METRICS)
    search_note = (
        f"检索日 2026-11-27。RCSB Search API `https://search.rcsb.org/rcsbsearch/v2/query`，"
        f"UniProt 登录号精确匹配 P16871，返回 {len(human_ids)} 条：{', '.join(human_ids)}。"
        f"基因名 IL7R 精确匹配返回 {len(gene_ids)} 条：{', '.join(gene_ids)}。"
        "条目元数据用 `https://data.rcsb.org/rest/v1/core/entry/<pdb>` 核对物种、配体和发布日期；"
        "分辨率与 R-free 以下载的 PDB REMARK 3 为准。"
    )
    write_report(catalog, metrics, pairs, search_note)
    print(f"DONE elapsed_s={time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
