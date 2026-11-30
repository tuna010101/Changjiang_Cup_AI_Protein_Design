#!/usr/bin/env python3
"""Screen RCSB structures of human TL1A / TNFSF15 (UniProt O95150).

Reads files already downloaded under data/pdbs/raw/. Writes the catalog,
canonical WT PDBs / FASTA, target_analysis.json, and the selection audit.
Residue numbers in the clean PDBs are UniProt O95150 positions.
"""

from __future__ import annotations

import csv
import json
import re
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang/other_tracks/track05_tl1a")
RAW = ROOT / "data" / "pdbs" / "raw"
OUT = ROOT / "data" / "pdbs"
SCRIPT_PDBS = [
    "2O0O", "2QE3", "2RE9", "2RJK", "2RJL", "3K51", "3MI8", "5YEV", "5YGP", "5YGS",
]
REF_PDB = "2RE9"
UNI_ACC = "O95150"
OFF_LO, OFF_HI = 72, 251
CONTACT_A = 4.5
CORE_A = 3.5
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_3 = {v: k for k, v in AA3.items() if k != "MSE"}
BUFFER = {
    "HOH", "WAT", "DOD", "MG", "GOL", "SO4", "EDO", "PEG", "ACT", "CL", "NA",
    "ZN", "CA", "PO4", "DMS", "TRS", "EPE", "MES", "PG4", "PGE", "MPD", "CIT",
    "FMT", "ACE", "NH4", "K", "CD", "NI", "CO", "MN", "NO3", "SCN", "IPA",
    "BME", "UNX", "UNL", "EOH", "MOH", "IMD", "AZI", "NO3", "SO4", "PO4",
    "PEG", "PG0", "P6G", "1PE", "PE4", "PE3", "DTT", "BCT", "BEN", "FLC",
}
GLYCAN = {
    "NAG", "NDG", "BMA", "MAN", "GAL", "FUC", "NGA", "A2G", "FUL", "SIA",
    "SLB", "BGC", "GLC", "MAV", "NAN", "RAM", "XYS", "GLA", "GZL", "PA1",
    "BM3", "MMA", "GLB", "BDP", "NGA", "4N2",
}


def read_uniprot_fasta(path: Path) -> str:
    seq = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            continue
        seq.append(line.strip())
    return "".join(seq)


def load_json(path: Path):
    if not path.exists() or path.stat().st_size < 150:
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "status" in data and "entity_poly" not in data and "struct" not in data and "pdbx_struct_assembly" not in data:
        if isinstance(data, dict) and ("entity_poly" in data or "struct" in data or "pdbx_struct_assembly" in data):
            return data
        if isinstance(data, dict) and data.get("status") in (404, "404"):
            return None
    return data


def parse_header(text: str) -> dict:
    title_parts = []
    expdta = ""
    for line in text.splitlines():
        if line.startswith("TITLE "):
            title_parts.append(line[10:].strip())
        elif line.startswith("EXPDTA"):
            expdta = line[6:].strip()
    res = re.search(r"^REMARK   2 RESOLUTION\.\s+([0-9.]+) ANGSTROMS\.", text, re.M)
    rfree = re.search(r"^REMARK   3   FREE R VALUE\s+:\s+([0-9.]+)\s*$", text, re.M)
    cryst = re.search(r"^CRYST1.{49}(.{11})", text, re.M)
    space = cryst.group(1).strip() if cryst else ""
    return {
        "title_pdb": " ".join(title_parts).replace("  ", " ").strip(),
        "method": expdta,
        "resolution_A": float(res.group(1)) if res else None,
        "r_free": float(rfree.group(1)) if rfree else None,
        "space_group": space,
    }


def element_of(line: str) -> str:
    if len(line) >= 78 and line[76:78].strip():
        return line[76:78].strip().upper()
    name = line[12:16].strip()
    return name[0].upper()


def _consume_atom(line: str, residues: dict, het_atoms: list) -> None:
    alt = line[16]
    resname = line[17:20].strip()
    chain = line[21]
    try:
        resseq = int(line[22:26])
    except ValueError:
        return
    icode = line[26]
    atom = line[12:16].strip()
    try:
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        occ = float(line[54:60] or 1.0)
        b = float(line[60:66] or 0.0)
    except ValueError:
        return
    elem = element_of(line)
    if elem == "H":
        return
    if line.startswith("HETATM") or resname not in AA3:
        het_atoms.append({
            "resname": resname, "chain": chain, "resseq": resseq,
            "atom": atom, "xyz": np.array([x, y, z], dtype=float),
            "elem": elem,
        })
        return
    key = (chain, resseq, icode, resname)
    rec = residues.setdefault(key, {"atoms": {}, "altlocs": set()})
    rec["altlocs"].add(alt)
    if atom in rec["atoms"] and alt not in (" ", "A"):
        return
    if atom in rec["atoms"] and rec["atoms"][atom]["alt"] == " " and alt == "A":
        return
    rec["atoms"][atom] = {
        "xyz": np.array([x, y, z], dtype=float),
        "occ": occ, "b": b, "elem": elem, "alt": alt, "line": line,
    }


def _residues_to_chains(residues: dict) -> dict:
    chains = {}
    for (chain, resseq, icode, resname), rec in residues.items():
        chains.setdefault(chain, {})[(resseq, icode)] = {
            "resname": resname,
            "aa": AA3[resname],
            "atoms": rec["atoms"],
            "altlocs": rec["altlocs"],
        }
    return chains


def parse_structure(path: Path) -> dict:
    """Parse ATOM/HETATM. Biological-assembly files repeat chain IDs in
    successive MODEL records; those copies are renamed A, B, C, ... in order."""
    text = path.read_text(errors="replace")
    models: list[tuple[dict, list]] = []
    residues: dict = {}
    het_atoms: list = []

    def close() -> None:
        nonlocal residues, het_atoms
        if residues or het_atoms:
            models.append((residues, het_atoms))
        residues = {}
        het_atoms = []

    for line in text.splitlines():
        if line.startswith("MODEL ") or line.startswith("ENDMDL"):
            close()
            continue
        if line.startswith("ATOM  ") or line.startswith("HETATM"):
            _consume_atom(line, residues, het_atoms)
    close()

    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chains: dict = {}
    het: list = []
    if len(models) <= 1:
        residues, het_atoms = models[0] if models else ({}, [])
        chains = _residues_to_chains(residues)
        het = het_atoms
    else:
        slot = 0
        for residues, het_atoms in models:
            local = _residues_to_chains(residues)
            mapping = {}
            for chain in sorted(local):
                if slot >= len(alphabet):
                    raise RuntimeError(f"too many assembly chains in {path.name}")
                mapping[chain] = alphabet[slot]
                slot += 1
                chains[mapping[chain]] = local[chain]
            for item in het_atoms:
                copied = dict(item)
                copied["chain"] = mapping.get(item["chain"], item["chain"])
                het.append(copied)
    return {"header_text": text, "header": parse_header(text), "chains": chains, "het": het, "n_models": len(models)}


def ca_of(res) -> np.ndarray | None:
    atom = res["atoms"].get("CA")
    return None if atom is None else atom["xyz"]


def heavy_xyz(res) -> np.ndarray:
    pts = [a["xyz"] for a in res["atoms"].values() if a["elem"] != "H"]
    if not pts:
        return np.zeros((0, 3))
    return np.vstack(pts)


def align_to_ref(query: str, ref: str) -> list[int | None]:
    """Semi-global alignment. Maps each query index to a ref index or None."""
    if not query:
        return []
    idx = ref.find(query)
    if idx >= 0:
        return list(range(idx, idx + len(query)))
    n, m = len(query), len(ref)
    gap = -2
    score = [[0] * (m + 1) for _ in range(n + 1)]
    ptr = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = gap * i
        ptr[i][0] = 1
    for j in range(1, m + 1):
        score[0][j] = 0
        ptr[0][j] = 2
    for i in range(1, n + 1):
        qa = query[i - 1]
        row = score[i]
        prev = score[i - 1]
        for j in range(1, m + 1):
            diag = prev[j - 1] + (2 if qa == ref[j - 1] else -1)
            up = prev[j] + gap
            left = row[j - 1] + gap
            best, which = diag, 0
            if up > best:
                best, which = up, 1
            if left > best:
                best, which = left, 2
            row[j] = best
            ptr[i][j] = which
    j = max(range(m + 1), key=lambda jj: score[n][jj])
    i = n
    mapping = [None] * n
    while i > 0 and j >= 0:
        which = ptr[i][j]
        if j == 0 or which == 1:
            i -= 1
            continue
        if which == 0:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        else:
            j -= 1
    return mapping


def entity_records(pdb_id: str) -> list[dict]:
    out = []
    for eid in (1, 2, 3, 4):
        data = load_json(RAW / f"{pdb_id}_entity{eid}.json")
        if not data or "entity_poly" not in data:
            continue
        poly = data["entity_poly"]
        seq = (poly.get("pdbx_seq_one_letter_code_can") or poly.get("pdbx_seq_one_letter_code") or "")
        seq = re.sub(r"\s+", "", seq).replace("(MSE)", "M")
        seq = "".join(ch for ch in seq if ch.isalpha() or ch == "?")
        refs = ((data.get("rcsb_polymer_entity_container_identifiers") or {}).get("reference_sequence_identifiers") or [])
        accessions = []
        for ref in refs:
            acc = ref.get("database_accession")
            if acc:
                accessions.append(acc)
        regions = []
        for block in data.get("rcsb_polymer_entity_align") or []:
            if block.get("reference_database_accession") in accessions or block.get("reference_database_name") == "UniProt":
                regions.extend(block.get("aligned_regions") or [])
        o95150_regions = []
        for block in data.get("rcsb_polymer_entity_align") or []:
            if block.get("reference_database_accession") == UNI_ACC:
                o95150_regions.extend(block.get("aligned_regions") or [])
        mut_positions = []
        artifacts = []
        for feat in data.get("rcsb_polymer_entity_feature") or []:
            if feat.get("type") == "mutation":
                for pos in feat.get("feature_positions") or []:
                    mut_positions.append(pos.get("beg_seq_id"))
            if feat.get("type") == "artifact":
                artifacts.append({
                    "name": feat.get("name"),
                    "positions": feat.get("feature_positions"),
                })
        host = ""
        hosts = data.get("rcsb_entity_host_organism") or []
        if hosts:
            host = hosts[0].get("scientific_name") or ""
        organism = ""
        orgs = data.get("rcsb_entity_source_organism") or []
        if orgs:
            organism = orgs[0].get("scientific_name") or ""
        desc = ((data.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "").strip()
        out.append({
            "entity_id": str(eid),
            "seq": seq,
            "accessions": accessions,
            "o95150_regions": o95150_regions,
            "description": desc,
            "mutation_feature_seq_ids": [p for p in mut_positions if p is not None],
            "artifacts": artifacts,
            "host": host,
            "organism": organism,
            "is_o95150": UNI_ACC in accessions,
        })
    return out


def entity_pos_to_uniprot(entity_pos_1based: int, regions: list[dict]) -> int | None:
    for reg in regions:
        beg = int(reg["entity_beg_seq_id"])
        length = int(reg["length"])
        ref = int(reg["ref_beg_seq_id"])
        if beg <= entity_pos_1based < beg + length:
            return ref + (entity_pos_1based - beg)
    return None


def map_chain_to_entity(chain_res: dict, entity: dict) -> dict | None:
    items = sorted(chain_res.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    obs = "".join(res["aa"] for _, res in items)
    if len(obs) < 20 or not entity["seq"]:
        return None
    mapping = align_to_ref(obs, entity["seq"])
    n_id = 0
    n_aln = 0
    for aa, ent_i in zip(obs, mapping):
        if ent_i is None:
            continue
        n_aln += 1
        if aa == entity["seq"][ent_i]:
            n_id += 1
    if n_aln < 20 or n_id / max(len(obs), 1) < 0.55:
        return None
    return {
        "identity": n_id / len(obs),
        "n_aligned": n_aln,
        "obs_index_to_entity0": mapping,
        "items": items,
    }


def assign_chains(struct: dict, entities: list[dict]) -> dict:
    assigned = {}
    for chain, residues in struct["chains"].items():
        best = None
        best_score = 0.0
        for ent in entities:
            mapped = map_chain_to_entity(residues, ent)
            if mapped and mapped["identity"] > best_score:
                best = (ent, mapped)
                best_score = mapped["identity"]
        if best:
            assigned[chain] = {"entity": best[0], "map": best[1]}
    return assigned


def residue_table(assigned_chain: dict, uniprot: str) -> list[dict]:
    ent = assigned_chain["entity"]
    mapped = assigned_chain["map"]
    rows = []
    for (resseq, icode), res, ent0 in zip(
        [k for k, _ in mapped["items"]],
        [v for _, v in mapped["items"]],
        mapped["obs_index_to_entity0"],
    ):
        uni = None if ent0 is None else entity_pos_to_uniprot(ent0 + 1, ent["o95150_regions"])
        uni_aa = uniprot[uni - 1] if uni and 1 <= uni <= len(uniprot) else None
        ca = ca_of(res)
        b_ca = res["atoms"]["CA"]["b"] if "CA" in res["atoms"] else None
        rows.append({
            "auth_resseq": resseq,
            "icode": icode,
            "aa": res["aa"],
            "resname": res["resname"],
            "entity_pos": None if ent0 is None else ent0 + 1,
            "uniprot": uni,
            "uniprot_aa": uni_aa,
            "mutation": bool(uni_aa and res["aa"] != uni_aa and OFF_LO <= uni <= OFF_HI),
            "ca": ca,
            "b_ca": b_ca,
            "heavy": heavy_xyz(res),
            "altlocs": sorted(a for a in res["altlocs"] if a != " "),
            "atoms": res["atoms"],
        })
    return rows


def missing_segments(observed: set[int]) -> dict:
    missing = [i for i in range(OFF_LO, OFF_HI + 1) if i not in observed]
    if not missing:
        return {"internal": [], "n_terminal": [], "c_terminal": [], "all": []}
    runs = []
    start = prev = missing[0]
    for pos in missing[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        runs.append((start, prev))
        start = prev = pos
    runs.append((start, prev))
    present = sorted(observed)
    lo = present[0] if present else None
    hi = present[-1] if present else None
    internal, n_term, c_term = [], [], []
    for a, b in runs:
        if lo is not None and b < lo:
            n_term.append([a, b])
        elif hi is not None and a > hi:
            c_term.append([a, b])
        else:
            internal.append([a, b])
    return {"internal": internal, "n_terminal": n_term, "c_terminal": c_term, "all": [[a, b] for a, b in runs]}


def fmt_runs(runs: list) -> str:
    if not runs:
        return ""
    parts = []
    for a, b in runs:
        parts.append(f"{a}" if a == b else f"{a}-{b}")
    return ";".join(parts)


def sequence_mutations(ent: dict, uniprot: str) -> list[dict]:
    muts = []
    for reg in ent["o95150_regions"]:
        beg = int(reg["entity_beg_seq_id"])
        length = int(reg["length"])
        ref = int(reg["ref_beg_seq_id"])
        for k in range(length):
            ent_i = beg - 1 + k
            uni_i = ref - 1 + k
            if ent_i < 0 or ent_i >= len(ent["seq"]) or uni_i < 0 or uni_i >= len(uniprot):
                continue
            if ent["seq"][ent_i] != uniprot[uni_i]:
                muts.append({
                    "uniprot": uni_i + 1,
                    "wt": uniprot[uni_i],
                    "pdb": ent["seq"][ent_i],
                    "entity_pos": ent_i + 1,
                })
    return muts


def tags_of(ent: dict) -> str:
    if not ent["seq"] or not ent["o95150_regions"]:
        return ""
    covered = set()
    for reg in ent["o95150_regions"]:
        beg = int(reg["entity_beg_seq_id"])
        for k in range(int(reg["length"])):
            covered.add(beg + k)
    extra = [i for i in range(1, len(ent["seq"]) + 1) if i not in covered]
    if not extra:
        return ""
    runs = []
    start = prev = extra[0]
    for pos in extra[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        runs.append((start, prev))
        start = prev = pos
    runs.append((start, prev))
    parts = []
    for a, b in runs:
        parts.append(ent["seq"][a - 1:b])
    return "+".join(parts)


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Proper-rotation RMSD. Rotation is applied on the left (R @ coords)."""
    if len(mobile) == 0:
        return float("nan")
    m = mobile - mobile.mean(axis=0)
    t = target - target.mean(axis=0)
    h = m.T @ t
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt = vt.copy()
        vt[-1, :] *= -1
        r = vt.T @ u.T
    rot = (r @ m.T).T
    return float(np.sqrt(np.mean(np.sum((rot - t) ** 2, axis=1))))


def ca_dict(rows: list[dict], require_wt: bool = False) -> dict[int, np.ndarray]:
    out = {}
    for row in rows:
        uni = row["uniprot"]
        if uni is None or row["ca"] is None:
            continue
        if not (OFF_LO <= uni <= OFF_HI):
            continue
        if require_wt and row["uniprot_aa"] and row["aa"] != row["uniprot_aa"]:
            continue
        out[uni] = row["ca"]
    return out


def pair_rmsd(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> tuple[float, int]:
    keys = sorted(set(a) & set(b))
    if len(keys) < 30:
        return float("nan"), len(keys)
    mobile = np.vstack([a[k] for k in keys])
    target = np.vstack([b[k] for k in keys])
    return kabsch_rmsd(mobile, target), len(keys)


def trimer_rmsd(query: list[dict[int, np.ndarray]], ref: list[dict[int, np.ndarray]]) -> tuple[float, int, tuple | None]:
    if len(query) < 3 or len(ref) < 3:
        return float("nan"), 0, None
    best = (float("inf"), 0, None)
    for perm in permutations(range(3)):
        keys_per = []
        mobile = []
        target = []
        ok = True
        for qi, ri in enumerate(perm):
            keys = sorted(set(query[qi]) & set(ref[ri]))
            if len(keys) < 30:
                ok = False
                break
            keys_per.append(keys)
            mobile.append(np.vstack([query[qi][k] for k in keys]))
            target.append(np.vstack([ref[ri][k] for k in keys]))
        if not ok:
            continue
        m = np.vstack(mobile)
        t = np.vstack(target)
        rmsd = kabsch_rmsd(m, t)
        n = int(m.shape[0])
        if rmsd < best[0]:
            best = (rmsd, n, perm)
    if best[2] is None:
        return float("nan"), 0, None
    return best


def min_dist_to_points(heavy: np.ndarray, cloud: np.ndarray) -> float:
    if heavy.size == 0 or cloud.size == 0:
        return float("inf")
    # chunk partner cloud if large
    best = float("inf")
    step = 2500
    for start in range(0, len(cloud), step):
        block = cloud[start:start + step]
        d = heavy[:, None, :] - block[None, :, :]
        val = np.sqrt(np.einsum("ijk,ijk->ij", d, d)).min()
        if val < best:
            best = float(val)
    return best


def cloud_of(rows: list[dict]) -> np.ndarray:
    blocks = [row["heavy"] for row in rows if row["heavy"].size]
    if not blocks:
        return np.zeros((0, 3))
    return np.vstack(blocks)


def contact_rows(query_rows: list[dict], partner_cloud: np.ndarray, cutoff: float = CONTACT_A) -> list[dict]:
    hits = []
    for row in query_rows:
        if row["uniprot"] is None or not (OFF_LO <= row["uniprot"] <= OFF_HI):
            continue
        dist = min_dist_to_points(row["heavy"], partner_cloud)
        if dist <= cutoff:
            hits.append({
                "uniprot": row["uniprot"],
                "aa": row["aa"],
                "wt": row["uniprot_aa"],
                "min_dist": round(dist, 2),
                "auth_resseq": row["auth_resseq"],
            })
    return hits


def sequons(seq: str) -> list[dict]:
    out = []
    window = seq[OFF_LO - 1:OFF_HI]
    for m in re.finditer(r"N[^P][ST]", window):
        uni = OFF_LO + m.start()
        out.append({"uniprot": uni, "motif": m.group(0), "local": m.start() + 1})
    return out


def fmt_float(val, digits=2):
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return ""
    return f"{val:.{digits}f}"


def partner_class(ent: dict) -> str:
    acc = ",".join(ent["accessions"])
    desc = ent["description"]
    blob = f"{acc} {desc}".lower()
    if "O95407" in ent["accessions"] or "decoy receptor 3" in blob or "6b" in blob and "receptor" in blob:
        return "DcR3"
    if "Q93038" in ent["accessions"] or "tnfrsf25" in blob or blob.startswith("dr3"):
        return "DR3"
    if any(k in blob for k in ("fab", "antibody", "nanobody", "vhh", "immunoglobulin")):
        return "antibody"
    return desc or acc or "partner"


def rewrite_atom(line: str, serial: int, chain: str, resseq: int) -> str:
    core = line.rstrip("\n")
    if len(core) < 66:
        core = core.ljust(66)
    out = f"{core[:6]}{serial:5d}{core[11:16]} {core[17:21]}{chain}{resseq:4d} {core[27:]}"
    return out.rstrip()


def write_pdb(path: Path, chain_rows: list[tuple[str, list[dict]]], remarks: list[str]) -> None:
    lines = [
        "HEADER    TL1A / TNFSF15 CANONICAL TARGET",
        "TITLE     HUMAN TL1A O95150 LEU72-LEU251 CLEANED FROM 2RE9",
    ]
    for remark in remarks:
        lines.append(f"REMARK   1 {remark}"[:80])
    serial = 1
    prev_chain = None
    for chain, rows in chain_rows:
        if prev_chain is not None:
            lines.append(f"TER   {serial:5d}      {AA1_3.get(chain_rows[chain_rows.index((chain, rows)) - 1][1][-1]['aa'], 'GLY'):>3s} {prev_chain}{chain_rows[chain_rows.index((chain, rows)) - 1][1][-1]['uniprot']:4d}")
            serial += 1
        prev_chain = chain
        for row in rows:
            if row["uniprot"] is None or not (OFF_LO <= row["uniprot"] <= OFF_HI):
                continue
            if row["uniprot_aa"] and row["aa"] != row["uniprot_aa"]:
                continue
            atom_names = list(row["atoms"].keys())
            # preserve file order: N, CA, C, O, then the rest as stored
            for name in atom_names:
                atom = row["atoms"][name]
                if atom["elem"] == "H":
                    continue
                lines.append(rewrite_atom(atom["line"], serial, chain, row["uniprot"]))
                serial += 1
    if chain_rows and chain_rows[-1][1]:
        last = chain_rows[-1][1][-1]
        lines.append(f"TER   {serial:5d}      {AA1_3[last['aa']]:>3s} {chain_rows[-1][0]}{last['uniprot']:4d}")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def runs_to_text(runs: list) -> str:
    if not runs:
        return "无"
    return "、".join(f"{a}–{b}" if a != b else str(a) for a, b in runs)


def main() -> None:
    uniprot = read_uniprot_fasta(RAW / "O95150.fasta")
    assert len(uniprot) == 251, len(uniprot)
    official = uniprot[OFF_LO - 1:OFF_HI]
    assert len(official) == 180 and official[0] == "L" and official[-1] == "L"
    seq_sites = sequons(uniprot)

    search = json.loads((RAW / "rcsb_search_summary.json").read_text())
    ref_struct = None
    ref_rows = None
    parsed = {}

    for pdb_id in SCRIPT_PDBS:
        asu = parse_structure(RAW / f"{pdb_id}.pdb")
        bio_path = RAW / f"{pdb_id}.pdb1"
        bio = parse_structure(bio_path) if bio_path.exists() else asu
        entry = load_json(RAW / f"{pdb_id}_entry.json") or {}
        assembly = load_json(RAW / f"{pdb_id}_assembly1.json") or {}
        entities = entity_records(pdb_id)
        asu_asg = assign_chains(asu, entities)
        bio_asg = assign_chains(bio, entities)
        parsed[pdb_id] = {
            "asu": asu, "bio": bio, "entry": entry, "assembly": assembly,
            "entities": entities, "asu_asg": asu_asg, "bio_asg": bio_asg,
        }

    # Reference protomer / trimer from 2RE9 ASU (biological trimer is the ASU).
    ref = parsed[REF_PDB]
    ref_o_chains = []
    ref_chain_rows = {}
    for chain, payload in sorted(ref["asu_asg"].items()):
        if not payload["entity"]["is_o95150"]:
            continue
        rows = residue_table(payload, uniprot)
        ref_chain_rows[chain] = rows
        ref_o_chains.append(chain)
    assert ref_o_chains[:3] == ["A", "B", "C"], ref_o_chains
    ref_ca = {ch: ca_dict(ref_chain_rows[ch]) for ch in ("A", "B", "C")}
    ref_protomer = ref_ca["A"]
    b_vs_a, n_ba = pair_rmsd(ref_ca["B"], ref_ca["A"])
    if not (n_ba > 100 and b_vs_a < 2.0):
        raise SystemExit(f"2RE9 chain B vs A superposition failed: RMSD {b_vs_a} on {n_ba} Cα")

    records = []
    details = {}
    for pdb_id in SCRIPT_PDBS:
        bundle = parsed[pdb_id]
        asu, bio = bundle["asu"], bundle["bio"]
        entry, assembly = bundle["entry"], bundle["assembly"]
        entities = bundle["entities"]
        header = asu["header"]
        acc = entry.get("rcsb_accession_info") or {}
        release = (acc.get("initial_release_date") or "")[:10]
        title = ((entry.get("struct") or {}).get("title") or header["title_pdb"]).strip()
        asm = assembly.get("pdbx_struct_assembly") or {}
        sym_list = assembly.get("rcsb_struct_symmetry") or []
        sym = next((s for s in sym_list if s.get("kind") == "Global Symmetry"), sym_list[0] if sym_list else {})
        stoich = ",".join(sym.get("stoichiometry") or [])
        o_entities = [e for e in entities if e["is_o95150"]]
        host = o_entities[0]["host"] if o_entities else (entities[0]["host"] if entities else "")
        organism = o_entities[0]["organism"] if o_entities else (entities[0]["organism"] if entities else "")

        asu_o = []
        asu_rows = {}
        for chain, payload in sorted(bundle["asu_asg"].items()):
            if payload["entity"]["is_o95150"]:
                asu_o.append(chain)
                asu_rows[chain] = residue_table(payload, uniprot)
        bio_o = []
        bio_rows = {}
        bio_partners = {}
        for chain, payload in sorted(bundle["bio_asg"].items()):
            rows = residue_table(payload, uniprot)
            if payload["entity"]["is_o95150"]:
                bio_o.append(chain)
                bio_rows[chain] = rows
            else:
                bio_partners[chain] = {"entity": payload["entity"], "rows": rows}

        # Per-chain observed set. Catalog uses the intersection across O95150 chains
        # and also stores each chain span.
        per_chain = []
        mutation_resolved = []
        bfactors = []
        altloc_n = 0
        for chain, rows in bio_rows.items():
            observed = {r["uniprot"] for r in rows if r["uniprot"] and OFF_LO <= r["uniprot"] <= OFF_HI}
            segs = missing_segments(observed)
            muts_here = [r for r in rows if r["mutation"]]
            mutation_resolved.extend({"chain": chain, **{k: r[k] for k in ("uniprot", "aa", "uniprot_aa")}} for r in muts_here)
            for r in rows:
                if r["b_ca"] is not None and r["uniprot"] and OFF_LO <= r["uniprot"] <= OFF_HI:
                    bfactors.append(r["b_ca"])
                if r["altlocs"]:
                    altloc_n += 1
            per_chain.append({
                "chain": chain,
                "n": len(observed),
                "min": min(observed) if observed else None,
                "max": max(observed) if observed else None,
                "missing": segs,
                "observed": observed,
            })
        if per_chain:
            inter = set.intersection(*(c["observed"] for c in per_chain)) if per_chain else set()
            union = set.union(*(c["observed"] for c in per_chain)) if per_chain else set()
        else:
            inter, union = set(), set()
        seg_inter = missing_segments(inter) if inter or per_chain else missing_segments(set())
        # mutations from the deposited entity sequence (includes unresolved sites)
        seq_muts = []
        for ent in o_entities:
            seq_muts.extend(sequence_mutations(ent, uniprot))
        # unique by uniprot
        seq_muts_u = {m["uniprot"]: m for m in seq_muts}
        tag = tags_of(o_entities[0]) if o_entities else ""

        # Glycans / het near TL1A
        tl1a_cloud_parts = [cloud_of(rows) for rows in bio_rows.values()]
        tl1a_cloud = np.vstack(tl1a_cloud_parts) if tl1a_cloud_parts else np.zeros((0, 3))
        glycan_hits = []
        ion_hits = []
        if tl1a_cloud.size:
            # group het by residue
            grouped = {}
            for het in bio["het"]:
                grouped.setdefault((het["chain"], het["resseq"], het["resname"]), []).append(het["xyz"])
            for (chain, resseq, resname), pts in grouped.items():
                if resname in BUFFER or resname in ("HOH", "WAT"):
                    continue
                cloud = np.vstack(pts)
                dist = min_dist_to_points(cloud, tl1a_cloud)
                rec_h = {"resname": resname, "chain": chain, "resseq": resseq, "min_dist": round(dist, 2)}
                if resname in GLYCAN and dist <= 6.0:
                    glycan_hits.append(rec_h)
                elif resname in GLYCAN:
                    glycan_hits.append(rec_h)
                elif dist <= CONTACT_A and resname not in BUFFER:
                    ion_hits.append(rec_h)

        # Sequon geometry versus other protomers (first TL1A chain that has the Asn)
        sequon_geom = []
        for site in seq_sites:
            best = None
            for chain, rows in bio_rows.items():
                row = next((r for r in rows if r["uniprot"] == site["uniprot"] and r["ca"] is not None), None)
                if row is None:
                    continue
                other = []
                for och, orows in bio_rows.items():
                    if och == chain:
                        continue
                    other.append(cloud_of(orows))
                other_cloud = np.vstack(other) if other else np.zeros((0, 3))
                dist_p = min_dist_to_points(row["ca"].reshape(1, 3), other_cloud) if other_cloud.size else float("inf")
                # partner protein
                pcloud = []
                for p in bio_partners.values():
                    pcloud.append(cloud_of(p["rows"]))
                partner_cloud = np.vstack(pcloud) if pcloud else np.zeros((0, 3))
                dist_r = min_dist_to_points(row["heavy"], partner_cloud) if partner_cloud.size else float("inf")
                cand = {
                    "uniprot": site["uniprot"],
                    "motif": site["motif"],
                    "chain": chain,
                    "resolved": True,
                    "dist_other_protomer_CA": None if np.isinf(dist_p) else round(float(dist_p), 2),
                    "dist_partner_heavy": None if np.isinf(dist_r) else round(float(dist_r), 2),
                }
                if best is None:
                    best = cand
            if best is None:
                best = {
                    "uniprot": site["uniprot"], "motif": site["motif"], "chain": "",
                    "resolved": False, "dist_other_protomer_CA": None, "dist_partner_heavy": None,
                }
            sequon_geom.append(best)

        # Partner contacts on the biological assembly
        partner_summary = []
        contact_by_class: dict[str, list] = {}
        per_chain_contacts = {}
        for chain, rows in bio_rows.items():
            for pchain, pdata in bio_partners.items():
                hits = contact_rows(rows, cloud_of(pdata["rows"]))
                if not hits:
                    continue
                klass = partner_class(pdata["entity"])
                per_chain_contacts.setdefault(chain, {}).setdefault(pchain, hits)
                contact_by_class.setdefault(klass, [])
                for hit in hits:
                    contact_by_class[klass].append({**hit, "tl1a_chain": chain, "partner_chain": pchain})
        # unique uniprot per class: minimum distance
        contact_unique = {}
        for klass, hits in contact_by_class.items():
            uniq = {}
            for hit in hits:
                cur = uniq.get(hit["uniprot"])
                if cur is None or hit["min_dist"] < cur["min_dist"]:
                    uniq[hit["uniprot"]] = hit
            contact_unique[klass] = [uniq[k] for k in sorted(uniq)]
            n_chains = {}
            for hit in hits:
                n_chains.setdefault(hit["uniprot"], set()).add(hit["tl1a_chain"])
            for item in contact_unique[klass]:
                item["n_tl1a_chains"] = len(n_chains[item["uniprot"]])
            accs = sorted({
                ",".join(bio_partners[h["partner_chain"]]["entity"]["accessions"])
                for h in hits
            })
            partner_summary.append({
                "class": klass,
                "accessions": accs,
                "n_residues": len(contact_unique[klass]),
                "residues": contact_unique[klass],
            })

        # How many TL1A chains does each partner chain touch?
        partner_span = []
        for pchain, pdata in bio_partners.items():
            touched = []
            for tchain, by_p in per_chain_contacts.items():
                if pchain in by_p:
                    touched.append(tchain)
            if touched:
                partner_span.append({
                    "partner_chain": pchain,
                    "class": partner_class(pdata["entity"]),
                    "n_tl1a_chains": len(touched),
                    "tl1a_chains": "".join(touched),
                })

        # RMSD versus 2RE9
        q_cas = [ca_dict(bio_rows[ch]) for ch in bio_o]
        protomer_vals = []
        for cas in q_cas:
            rmsd, n = pair_rmsd(cas, ref_protomer)
            protomer_vals.append({"rmsd": rmsd, "n": n})
        finite = [v for v in protomer_vals if v["n"] >= 30 and not np.isnan(v["rmsd"])]
        if finite:
            protomer_min = min(finite, key=lambda v: v["rmsd"])
        else:
            protomer_min = {"rmsd": float("nan"), "n": 0}
        tri_rmsd, tri_n, tri_perm = trimer_rmsd(q_cas[:3], [ref_ca["A"], ref_ca["B"], ref_ca["C"]]) if len(q_cas) >= 3 else (float("nan"), 0, None)

        # Inter-protomer contacts for homotrimers (biological assembly)
        pair_contacts = []
        if len(bio_o) >= 2:
            for i, c1 in enumerate(bio_o):
                for c2 in bio_o[i + 1:]:
                    hits = contact_rows(bio_rows[c1], cloud_of(bio_rows[c2]))
                    back = contact_rows(bio_rows[c2], cloud_of(bio_rows[c1]))
                    pair_contacts.append({
                        "pair": f"{c1}{c2}",
                        "n_c1": len(hits),
                        "n_c2": len(back),
                        "c1_residues": [h["uniprot"] for h in hits],
                        "c2_residues": [h["uniprot"] for h in back],
                        "c1": hits,
                        "c2": back,
                    })

        mean_b = float(np.mean(bfactors)) if bfactors else float("nan")
        n_obs_vals = sorted({c["n"] for c in per_chain})
        span_vals = sorted({(c["min"], c["max"]) for c in per_chain})
        note_bits = []
        if not o_entities:
            acc_txt = ",".join(entities[0]["accessions"]) if entities else ""
            note_bits.append(f"no O95150 polymer; accession {acc_txt}; {title}")
        if seq_muts_u:
            note_bits.append("engineered mutations " + ",".join(
                f"{m['wt']}{m['uniprot']}{m['pdb']} (entity {m['entity_pos']}; title-style {m['wt']}{m['entity_pos']}{m['pdb']})"
                for m in seq_muts_u.values()
            ))
        if tag:
            note_bits.append(f"tag {tag}")

        rec = {
            "pdb_id": pdb_id,
            "title": title,
            "method": header["method"],
            "resolution_A": header["resolution_A"],
            "r_free": header["r_free"],
            "release_date": release,
            "space_group": header["space_group"],
            "asu_chains": "".join(sorted(asu["chains"])),
            "asu_o95150_chains": "".join(asu_o),
            "bio_oligomer": asm.get("oligomeric_details") or "",
            "bio_stoichiometry": stoich,
            "bio_symmetry": sym.get("symbol") or "",
            "bio_o95150_chains": "".join(bio_o),
            "host": host,
            "organism": organism,
            "n_observed": "" if not n_obs_vals else ",".join(str(v) for v in n_obs_vals),
            "span": "" if not span_vals else ";".join(
                "" if a is None else f"{a}-{b}" for a, b in span_vals
            ),
            "missing_internal": fmt_runs(seg_inter["internal"]) if per_chain else "",
            "missing_n": fmt_runs(seg_inter["n_terminal"]) if per_chain else "",
            "missing_c": fmt_runs(seg_inter["c_terminal"]) if per_chain else "",
            "mutations": ",".join(
                f"{m['wt']}{m['uniprot']}{m['pdb']}" for m in sorted(seq_muts_u.values(), key=lambda m: m["uniprot"])
            ),
            "tags": tag,
            "mean_ca_bfactor": mean_b,
            "n_altloc_residues": altloc_n if per_chain else 0,
            "sequons": ",".join(f"N{s['uniprot']}({s['motif']})" for s in seq_sites) if o_entities else "",
            "observed_glycans": ",".join(f"{g['resname']}{g['chain']}{g['resseq']}:{g['min_dist']}" for g in glycan_hits) if glycan_hits else ("none" if o_entities else ""),
            "partners": ";".join(f"{p['class']}[{','.join(p['accessions'])}]:{p['n_residues']}" for p in partner_summary),
            "partner_contacts": ";".join(
                f"{p['class']}:" + ",".join(f"{r['uniprot']}({r['min_dist']})" for r in p["residues"])
                for p in partner_summary
            ),
            "rmsd_protomer": protomer_min["rmsd"],
            "rmsd_protomer_n": protomer_min["n"],
            "rmsd_trimer": tri_rmsd,
            "rmsd_trimer_n": tri_n,
            "note": "; ".join(note_bits),
        }
        records.append(rec)
        details[pdb_id] = {
            "record": rec,
            "per_chain": [{k: v for k, v in c.items() if k != "observed"} | {"n_observed_set": c["n"]} for c in per_chain],
            "seq_mutations": list(seq_muts_u.values()),
            "mutation_feature_seq_ids": o_entities[0]["mutation_feature_seq_ids"] if o_entities else [],
            "sequon_geom": sequon_geom,
            "partner_summary": partner_summary,
            "partner_span": partner_span,
            "pair_contacts": [
                {"pair": p["pair"], "n_c1": p["n_c1"], "n_c2": p["n_c2"],
                 "c1_residues": p["c1_residues"], "c2_residues": p["c2_residues"]}
                for p in pair_contacts
            ],
            "pair_contacts_full": pair_contacts,
            "glycan_hits": glycan_hits,
            "nearby_het": ion_hits,
            "protomer_rmsds": protomer_vals,
            "trimer_perm": None if tri_perm is None else [bio_o[i] + "->" + "ABC"[tri_perm[i]] for i in range(3)],
            "bio_o_chains": bio_o,
            "q_index": {ch: i for i, ch in enumerate(bio_o)},
        }

    # 2RE9 asymmetry and AB / BC / CA clefts
    ref_detail = details[REF_PDB]
    pair_map = {p["pair"]: p for p in ref_detail["pair_contacts_full"]}
    # Walls of the AB cleft
    ab = pair_map.get("AB")
    if ab is None:
        raise SystemExit(f"2RE9 AB interface missing: {list(pair_map)}")
    wall_a = {h["uniprot"]: h for h in ab["c1"]}  # A facing B
    wall_b = {h["uniprot"]: h for h in ab["c2"]}  # B facing A

    # Chain C distance to AB-interface atoms
    rows_a = ref_chain_rows["A"]
    rows_b = ref_chain_rows["B"]
    rows_c = ref_chain_rows["C"]
    iface_atoms = []
    iface_res_within_c = []
    for row in rows_a:
        if row["uniprot"] in wall_a and row["heavy"].size:
            dist = min_dist_to_points(row["heavy"], cloud_of(rows_c))
            iface_atoms.append(dist)
            if dist <= CONTACT_A:
                iface_res_within_c.append(("A", row["uniprot"], round(dist, 2)))
    for row in rows_b:
        if row["uniprot"] in wall_b and row["heavy"].size:
            dist = min_dist_to_points(row["heavy"], cloud_of(rows_c))
            iface_atoms.append(dist)
            if dist <= CONTACT_A:
                iface_res_within_c.append(("B", row["uniprot"], round(dist, 2)))
    chain_c_min = float(min(iface_atoms)) if iface_atoms else float("nan")

    # Map 3K51 (and 3MI8) TL1A chains onto 2RE9 A/B/C, then read the DcR3 sitting on the AB cleft.
    def epitope_on_ab(pdb_id: str) -> dict:
        det = details[pdb_id]
        bio_o = det["bio_o_chains"]
        if len(bio_o) < 3:
            return {"error": "fewer than 3 TL1A chains"}
        q_cas = []
        for ch in bio_o:
            payload = parsed[pdb_id]["bio_asg"][ch]
            q_cas.append(ca_dict(residue_table(payload, uniprot)))
        rmsd, n, perm = trimer_rmsd(q_cas[:3], [ref_ca["A"], ref_ca["B"], ref_ca["C"]])
        if perm is None:
            return {"error": "trimer superposition failed", "rmsd": rmsd}
        q_to_ref = {bio_o[i]: "ABC"[perm[i]] for i in range(3)}
        ref_to_q = {v: k for k, v in q_to_ref.items()}
        # rebuild per-chain contact hits from stored full partner contacts is not per DcR3.
        # Recompute quickly from parsed bio rows.
        bio_asg = parsed[pdb_id]["bio_asg"]
        tl1a_rows = {ch: residue_table(bio_asg[ch], uniprot) for ch in bio_o}
        partners = []
        for ch, payload in bio_asg.items():
            if payload["entity"]["is_o95150"]:
                continue
            partners.append((ch, payload))
        dcr3_views = []
        for pchain, payload in partners:
            if partner_class(payload["entity"]) != "DcR3":
                continue
            pcloud = cloud_of(residue_table(payload, uniprot))
            touched = {}
            for tch, rows in tl1a_rows.items():
                hits = contact_rows(rows, pcloud)
                if hits:
                    touched[q_to_ref[tch]] = hits
            dcr3_views.append({"partner_chain": pchain, "walls": touched, "n_tl1a": len(touched)})
        ab_views = [v for v in dcr3_views if set(v["walls"]) >= {"A", "B"}]
        # A view stores hits on the reference-mapped chain.
        wall_a_hits = {}
        wall_b_hits = {}
        if ab_views:
            view = ab_views[0]
            for hit in view["walls"].get("A", []):
                wall_a_hits[hit["uniprot"]] = hit
            for hit in view["walls"].get("B", []):
                wall_b_hits[hit["uniprot"]] = hit
        return {
            "rmsd_trimer": None if np.isnan(rmsd) else round(rmsd, 3),
            "n_ca": n,
            "map": q_to_ref,
            "n_dcr3": len(dcr3_views),
            "dcr3_n_tl1a": [v["n_tl1a"] for v in dcr3_views],
            "wall_A": [wall_a_hits[k] for k in sorted(wall_a_hits)],
            "wall_B": [wall_b_hits[k] for k in sorted(wall_b_hits)],
            "all_unique": sorted(set(wall_a_hits) | set(wall_b_hits)),
        }

    epi_3k51 = epitope_on_ab("3K51")
    epi_3mi8 = epitope_on_ab("3MI8")

    def residue_set(epi, wall):
        return {h["uniprot"] for h in epi.get(wall, [])}

    set_a_51 = residue_set(epi_3k51, "wall_A")
    set_b_51 = residue_set(epi_3k51, "wall_B")
    set_a_18 = residue_set(epi_3mi8, "wall_A")
    set_b_18 = residue_set(epi_3mi8, "wall_B")
    union_51 = set_a_51 | set_b_51
    union_18 = set_a_18 | set_b_18
    jacc = (len(union_51 & union_18) / len(union_51 | union_18)) if (union_51 or union_18) else float("nan")

    resolved_2re9 = set(ref_ca["A"]) & set(ref_ca["B"]) & set(ref_ca["C"])
    unresolved_epi = sorted(p for p in union_51 if p not in resolved_2re9)

    def core(hits, resolved):
        out = []
        for hit in hits:
            if hit["uniprot"] not in resolved:
                continue
            if hit["min_dist"] <= CORE_A:
                out.append(hit)
        return out

    core_a = core(epi_3k51.get("wall_A", []), resolved_2re9)
    core_b = core(epi_3k51.get("wall_B", []), resolved_2re9)
    full_a = [h for h in epi_3k51.get("wall_A", []) if h["uniprot"] in resolved_2re9]
    full_b = [h for h in epi_3k51.get("wall_B", []) if h["uniprot"] in resolved_2re9]

    def annotate_cleft(hits, self_rows, other_rows, third_rows):
        by = {r["uniprot"]: r for r in self_rows}
        other_cloud = cloud_of(other_rows)
        third_cloud = cloud_of(third_rows)
        out = []
        for hit in hits:
            row = by.get(hit["uniprot"])
            if row is None:
                continue
            d_other = min_dist_to_points(row["heavy"], other_cloud)
            d_third = min_dist_to_points(row["heavy"], third_cloud)
            item = dict(hit)
            item["dist_other_protomer"] = round(float(d_other), 2)
            item["dist_third_protomer"] = round(float(d_third), 2)
            if d_other <= 5.0:
                item["cleft_class"] = "groove"
            elif d_other <= 8.0:
                item["cleft_class"] = "rim"
            else:
                item["cleft_class"] = "periphery"
            out.append(item)
        return out

    full_a = annotate_cleft(full_a, rows_a, rows_b, rows_c)
    full_b = annotate_cleft(full_b, rows_b, rows_a, rows_c)
    groove_a = [h for h in full_a if h["cleft_class"] == "groove"]
    groove_b = [h for h in full_b if h["cleft_class"] == "groove"]
    rim_a = [h for h in full_a if h["cleft_class"] == "rim"]
    rim_b = [h for h in full_b if h["cleft_class"] == "rim"]
    peri_a = [h for h in full_a if h["cleft_class"] == "periphery"]
    peri_b = [h for h in full_b if h["cleft_class"] == "periphery"]
    epi_to_c = [h["dist_third_protomer"] for h in full_a + full_b]

    def hotspot_string(hits_a, hits_b) -> str:
        parts = [f"A{h['uniprot']}" for h in hits_a] + [f"B{h['uniprot']}" for h in hits_b]
        return ",".join(parts)

    # Inter-protomer positions on AB that DcR3 does not touch (trimer core, not the receptor epitope)
    inter_only_a = sorted(set(wall_a) - union_51)
    inter_only_b = sorted(set(wall_b) - union_51)

    # Intra-protomer receptor contacts: DcR3 contacts that are not on the AB walls of 2RE9
    intra_a = sorted(set_a_51 - set(wall_a))
    intra_b = sorted(set_b_51 - set(wall_b))

    # Lengths from resolved 2RE9
    nA = len(ref_ca["A"])
    nB = len(ref_ca["B"])
    nC = len(ref_ca["C"])
    lengths = {
        "official_protomer": OFF_HI - OFF_LO + 1,
        "official_dimer": 2 * (OFF_HI - OFF_LO + 1),
        "official_trimer": 3 * (OFF_HI - OFF_LO + 1),
        "resolved_chainA": nA,
        "resolved_chainB": nB,
        "resolved_chainC": nC,
        "resolved_dimerAB": nA + nB,
        "resolved_trimer": nA + nB + nC,
        "esmfold2_complex_protomer_plus_binder_40_100": [nA + 40, nA + 100],
        "esmfold2_complex_dimer_plus_binder_40_100": [nA + nB + 40, nA + nB + 100],
        "esmfold2_complex_trimer_plus_binder_40_100": [nA + nB + nC + 40, nA + nB + nC + 100],
    }

    # Disulfides in 2RE9 chain A
    disulfides = []
    cys = [r for r in rows_a if r["aa"] == "C" and "SG" in r["atoms"]]
    for i, r1 in enumerate(cys):
        for r2 in cys[i + 1:]:
            d = float(np.linalg.norm(r1["atoms"]["SG"]["xyz"] - r2["atoms"]["SG"]["xyz"]))
            if d < 2.5:
                disulfides.append({
                    "uniprot": [r1["uniprot"], r2["uniprot"]],
                    "sg_distance": round(d, 2),
                })

    # Sequon distances to epitope Cα on 2RE9 chain A
    epi_ca = []
    for row in rows_a:
        if row["uniprot"] in union_51 and row["ca"] is not None:
            epi_ca.append(row["ca"])
    epi_ca_arr = np.vstack(epi_ca) if epi_ca else np.zeros((0, 3))
    glycan_hazard = []
    for site in seq_sites:
        row = next((r for r in rows_a if r["uniprot"] == site["uniprot"]), None)
        if row is None or row["ca"] is None:
            glycan_hazard.append({**site, "resolved_in_2re9": False})
            continue
        dist_epi = min_dist_to_points(row["ca"].reshape(1, 3), epi_ca_arr) if epi_ca_arr.size else float("inf")
        dist_b = min_dist_to_points(row["ca"].reshape(1, 3), cloud_of(rows_b))
        glycan_hazard.append({
            **site,
            "resolved_in_2re9": True,
            "in_dcr3_epitope": site["uniprot"] in union_51,
            "dist_to_epitope_CA": None if np.isinf(dist_epi) else round(float(dist_epi), 2),
            "dist_to_chainB_heavy": None if np.isinf(dist_b) else round(float(dist_b), 2),
        })

    # Ranking for the WT coordinate template
    def rank_key(rec):
        mutant = 0 if rec["mutations"] == "" else 1
        asu_tri = 0 if len(rec["asu_o95150_chains"]) >= 3 else 1
        has = 0 if rec["asu_o95150_chains"] else 1
        res = rec["resolution_A"] if rec["resolution_A"] is not None else 99
        rfree = rec["r_free"] if rec["r_free"] is not None else 9
        nobs = int(rec["n_observed"].split(",")[0]) if rec["n_observed"] else 0
        return (has, mutant, asu_tri, res, rfree, -nobs)

    ranked = sorted(records, key=rank_key)
    primary = ranked[0]["pdb_id"]

    # Clean PDBs from 2RE9
    def wt_rows(chain):
        return [r for r in ref_chain_rows[chain] if r["uniprot"] and OFF_LO <= r["uniprot"] <= OFF_HI and r["aa"] == r["uniprot_aa"]]

    remarks = [
        "SOURCE PDB 2RE9 ASU CHAINS A B C. BIOLOGICAL ASSEMBLY IS THIS TRIMER.",
        "RESIDUE NUMBERS ARE UNIPROT O95150. RANGE LEU72-LEU251.",
        "WATERS, GLYCEROL AND MAGNESIUM REMOVED. EXPRESSION-TAG GLY EXCLUDED.",
        "UNMODELED IN 2RE9: SEE REMARKS BELOW. NO INTERNAL CHAIN BREAK.",
    ]
    miss = missing_segments(set(ref_ca["A"]))
    remarks.append("CHAIN A MISSING N-TERMINAL " + fmt_runs(miss["n_terminal"]) + " C-TERMINAL " + fmt_runs(miss["c_terminal"]))
    write_pdb(OUT / "tl1a_2re9_trimer_clean.pdb",
              [("A", wt_rows("A")), ("B", wt_rows("B")), ("C", wt_rows("C"))], remarks)
    write_pdb(OUT / "tl1a_2re9_dimerAB_clean.pdb",
              [("A", wt_rows("A")), ("B", wt_rows("B"))], remarks + [
                  "DIMER OF CHAINS A AND B. THIS PAIR IS ONE INTER-PROTOMER CLEFT."
              ])
    write_pdb(OUT / "tl1a_2re9_protomerA_clean.pdb",
              [("A", wt_rows("A"))], remarks + [
                  "SINGLE PROTOMER. DOES NOT CONTAIN THE INTER-PROTOMER CLEFT."
              ])
    fasta_path = OUT / "tl1a_official_wt.fasta"
    fasta_path.write_text(f">tl1a_O95150_Leu72-Leu251\n{official}\n")

    # Verify clean PDB sequences and numbering
    def verify(path: Path, chains: str) -> dict:
        st = parse_structure(path)
        info = {}
        for ch in chains:
            residues = st["chains"][ch]
            nums = sorted(k[0] for k in residues)
            seq = "".join(residues[(n, " ")]["aa"] for n in nums)
            expect = "".join(uniprot[n - 1] for n in nums)
            info[ch] = {
                "n": len(nums),
                "min": nums[0],
                "max": nums[-1],
                "matches_uniprot": seq == expect,
                "gaps": [f"{a}-{b}" for a, b in zip(nums, nums[1:]) if b > a + 1],
            }
        # no HETATM
        info["n_het"] = len(st["het"])
        return info

    verification = {
        "trimer": verify(OUT / "tl1a_2re9_trimer_clean.pdb", "ABC"),
        "dimer": verify(OUT / "tl1a_2re9_dimerAB_clean.pdb", "AB"),
        "protomer": verify(OUT / "tl1a_2re9_protomerA_clean.pdb", "A"),
        "fasta_len": len(official),
        "fasta_start_end": official[0] + official[-1],
    }

    # Self RMSD of clean trimer CA vs original should be ~0
    clean = parse_structure(OUT / "tl1a_2re9_trimer_clean.pdb")
    clean_ca = {}
    for ch, residues in clean["chains"].items():
        clean_ca[ch] = {}
        for (num, icode), res in residues.items():
            if icode == " " and "CA" in res["atoms"]:
                clean_ca[ch][num] = res["atoms"]["CA"]["xyz"]
    self_rmsd, self_n = pair_rmsd(clean_ca["A"], ref_ca["A"])

    # Interface table
    iface_path = OUT / "interface_residues.tsv"
    with iface_path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["source", "wall", "uniprot", "aa", "min_dist_A", "resolved_in_2re9_all_chains", "in_2re9_AB_wall"])
        for wall, hits, wallset in (
            ("3K51_DcR3_on_refA", epi_3k51.get("wall_A", []), wall_a),
            ("3K51_DcR3_on_refB", epi_3k51.get("wall_B", []), wall_b),
            ("3MI8_DcR3_on_refA", epi_3mi8.get("wall_A", []), wall_a),
            ("3MI8_DcR3_on_refB", epi_3mi8.get("wall_B", []), wall_b),
        ):
            for hit in hits:
                w.writerow([
                    wall, "receptor", hit["uniprot"], hit["aa"], f"{hit['min_dist']:.2f}",
                    "yes" if hit["uniprot"] in resolved_2re9 else "no",
                    "yes" if hit["uniprot"] in wallset else "no",
                ])
        for uni, hit in sorted(wall_a.items()):
            w.writerow(["2RE9_A_facing_B", "interprotomer", uni, hit["aa"], f"{hit['min_dist']:.2f}",
                        "yes" if uni in resolved_2re9 else "no", "yes"])
        for uni, hit in sorted(wall_b.items()):
            w.writerow(["2RE9_B_facing_A", "interprotomer", uni, hit["aa"], f"{hit['min_dist']:.2f}",
                        "yes" if uni in resolved_2re9 else "no", "yes"])

    # Catalog TSV
    columns = [
        "pdb_id", "title", "method", "resolution_A", "r_free", "release_date", "space_group",
        "asu_chains", "asu_o95150_chains", "bio_oligomer", "bio_stoichiometry", "bio_symmetry",
        "bio_o95150_chains", "organism", "host", "span_uniprot", "n_observed_in_72_251",
        "missing_internal", "missing_n_terminal", "missing_c_terminal", "mutations", "tags",
        "mean_ca_bfactor", "n_altloc_residues", "sequons", "observed_glycans", "partners",
        "partner_contact_residues_le_4.5A", "rmsd_ca_vs_2re9_protomerA", "n_ca_protomer",
        "rmsd_ca_vs_2re9_trimer", "n_ca_trimer", "note",
    ]
    catalog_path = OUT / "rcsb_catalog.tsv"
    with catalog_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for rec in records:
            w.writerow({
                "pdb_id": rec["pdb_id"],
                "title": rec["title"],
                "method": rec["method"],
                "resolution_A": fmt_float(rec["resolution_A"], 2),
                "r_free": fmt_float(rec["r_free"], 3),
                "release_date": rec["release_date"],
                "space_group": rec["space_group"],
                "asu_chains": rec["asu_chains"],
                "asu_o95150_chains": rec["asu_o95150_chains"],
                "bio_oligomer": rec["bio_oligomer"],
                "bio_stoichiometry": rec["bio_stoichiometry"],
                "bio_symmetry": rec["bio_symmetry"],
                "bio_o95150_chains": rec["bio_o95150_chains"],
                "organism": rec["organism"],
                "host": rec["host"],
                "span_uniprot": rec["span"],
                "n_observed_in_72_251": rec["n_observed"],
                "missing_internal": rec["missing_internal"],
                "missing_n_terminal": rec["missing_n"],
                "missing_c_terminal": rec["missing_c"],
                "mutations": rec["mutations"],
                "tags": rec["tags"],
                "mean_ca_bfactor": fmt_float(rec["mean_ca_bfactor"], 2),
                "n_altloc_residues": rec["n_altloc_residues"],
                "sequons": rec["sequons"],
                "observed_glycans": rec["observed_glycans"],
                "partners": rec["partners"],
                "partner_contact_residues_le_4.5A": rec["partner_contacts"],
                "rmsd_ca_vs_2re9_protomerA": fmt_float(rec["rmsd_protomer"], 3),
                "n_ca_protomer": rec["rmsd_protomer_n"] or "",
                "rmsd_ca_vs_2re9_trimer": fmt_float(rec["rmsd_trimer"], 3),
                "n_ca_trimer": rec["rmsd_trimer_n"] or "",
                "note": rec["note"],
            })

    # Pair counts for the audit
    pair_counts = {p["pair"]: (p["n_c1"], p["n_c2"]) for p in ref_detail["pair_contacts"]}

    decision = {
        "primary_coordinate_pdb": primary,
        "ranking": [r["pdb_id"] for r in ranked if r["asu_o95150_chains"] or r["bio_o95150_chains"]],
        "design_assembly_for_cleft": "2RE9_dimer_AB",
        "biological_reference_assembly": "2RE9_trimer_ABC",
        "single_protomer_preserves_cleft": False,
        "reason_dimer": {
            "ab_contact_counts": {"A_facing_B": pair_counts.get("AB", (None, None))[0],
                                  "B_facing_A": pair_counts.get("AB", (None, None))[1]},
            "all_pair_counts": {k: {"n_first": v[0], "n_second": v[1]} for k, v in pair_counts.items()},
            "chainC_min_heavy_dist_to_AB_interface_residues": None if np.isnan(chain_c_min) else round(chain_c_min, 2),
            "n_AB_interface_residues_within_4.5A_of_chainC": len(iface_res_within_c),
            "AB_interface_residues_within_4.5A_of_chainC": [
                {"chain": c, "uniprot": u, "min_dist": d} for c, u, d in iface_res_within_c
            ],
            "dcr3_3k51_tl1a_chains_per_receptor": epi_3k51.get("dcr3_n_tl1a"),
            "dcr3_3mi8_tl1a_chains_per_receptor": epi_3mi8.get("dcr3_n_tl1a"),
        },
        "lengths_aa": lengths,
        "disulfides_2re9_chainA": disulfides,
        "glycan_hazard_2re9_chainA": glycan_hazard,
        "epitope_3k51": {
            "trimer_rmsd_to_2re9": epi_3k51.get("rmsd_trimer"),
            "n_ca": epi_3k51.get("n_ca"),
            "chain_map_to_2re9": epi_3k51.get("map"),
            "wall_A": full_a,
            "wall_B": full_b,
            "groove_A": groove_a,
            "groove_B": groove_b,
            "rim_A": rim_a,
            "rim_B": rim_b,
            "periphery_A": peri_a,
            "periphery_B": peri_b,
            "min_dist_epitope_to_chainC": None if not epi_to_c else round(min(epi_to_c), 2),
            "core_A_le_3.5A": core_a,
            "core_B_le_3.5A": core_b,
            "unresolved_in_2re9": unresolved_epi,
        },
        "epitope_3mi8": {
            "trimer_rmsd_to_2re9": epi_3mi8.get("rmsd_trimer"),
            "wall_A_uniprot": sorted(set_a_18),
            "wall_B_uniprot": sorted(set_b_18),
            "jaccard_vs_3k51": None if isinstance(jacc, float) and np.isnan(jacc) else round(float(jacc), 3),
        },
        "interprotomer_not_dcr3": {"A_facing_B": inter_only_a, "B_facing_A": inter_only_b},
        "dcr3_contact_not_on_2re9_AB_wall": {"refA": intra_a, "refB": intra_b},
        "bindcraft": {
            "starting_pdb": "tl1a_2re9_dimerAB_clean.pdb",
            "chains": "A,B",
            "hotspot_groove_other_protomer_le_5A": hotspot_string(groove_a, groove_b),
            "hotspot_groove_plus_rim_le_8A": hotspot_string(groove_a + rim_a, groove_b + rim_b),
            "hotspot_core_le_3.5A": hotspot_string(core_a, core_b),
            "hotspot_full_le_4.5A": hotspot_string(full_a, full_b),
        },
        "self_rmsd_clean_chainA_vs_2re9": round(self_rmsd, 4),
        "self_rmsd_n": self_n,
        "verification": verification,
        "negative_searches": {
            k: search[k]["total_count"] for k in search
            if k.startswith("ft_") and search[k].get("total_count") == 0
        },
        "uniprot_o95150_ids": search.get("uniprot_O95150", {}).get("ids"),
        "fulltext_TL1A_ids": search.get("ft_TL1A", {}).get("ids"),
        "dr3_ids": search.get("uniprot_DR3_Q93038", {}).get("ids"),
        "dcr3_ids": search.get("uniprot_DcR3_O95407", {}).get("ids"),
        "computed_model_not_used": search.get("csm_uniprot_O95150", {}).get("ids"),
    }

    analysis = {
        "uniprot_accession": UNI_ACC,
        "official_range": [OFF_LO, OFF_HI],
        "official_sequence": official,
        "official_length": len(official),
        "retrieval_note": "RCSB Search API and Data API, local calendar date 2026-11-28. Experimental entries only.",
        "catalog": records,
        "decision": decision,
        "ref_2re9_chain_asymmetry_ca_rmsd_to_chainA": {
            ch: None if np.isnan(pair_rmsd(ref_ca[ch], ref_ca["A"])[0]) else round(pair_rmsd(ref_ca[ch], ref_ca["A"])[0], 3)
            for ch in ("A", "B", "C")
        },
        "files": {
            "catalog": str(catalog_path),
            "fasta": str(fasta_path),
            "trimer": str(OUT / "tl1a_2re9_trimer_clean.pdb"),
            "dimer": str(OUT / "tl1a_2re9_dimerAB_clean.pdb"),
            "protomer": str(OUT / "tl1a_2re9_protomerA_clean.pdb"),
            "interface_table": str(iface_path),
        },
    }
    # JSON cannot store numpy types; records already use plain python / rounded floats except nan.
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        if isinstance(obj, float):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return obj
        if isinstance(obj, (np.floating,)):
            val = float(obj)
            return None if np.isnan(val) or np.isinf(val) else val
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return obj

    if (OUT / "msa_meta.json").exists():
        analysis["msa"] = json.loads((OUT / "msa_meta.json").read_text())
    analysis = sanitize(analysis)
    (OUT / "target_analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n")
    write_audit(analysis)
    print(json.dumps({
        "primary": primary,
        "lengths": lengths,
        "mutations": {r["pdb_id"]: r["mutations"] for r in records},
        "spans": {r["pdb_id"]: r["span"] for r in records},
        "rmsd_trimer": {r["pdb_id"]: fmt_float(r["rmsd_trimer"], 3) for r in records},
        "rmsd_protomer": {r["pdb_id"]: fmt_float(r["rmsd_protomer"], 3) for r in records},
        "partners": {r["pdb_id"]: r["partners"] for r in records},
        "ab_counts": pair_counts,
        "chainC_min": decision["reason_dimer"]["chainC_min_heavy_dist_to_AB_interface_residues"],
        "chainC_n": decision["reason_dimer"]["n_AB_interface_residues_within_4.5A_of_chainC"],
        "epi_A": [h["uniprot"] for h in full_a],
        "epi_B": [h["uniprot"] for h in full_b],
        "core": decision["bindcraft"]["hotspot_core_le_3.5A"],
        "jaccard": decision["epitope_3mi8"]["jaccard_vs_3k51"],
        "dcr3_span_3k51": epi_3k51.get("dcr3_n_tl1a"),
        "glycan": glycan_hazard,
        "disulfides": disulfides,
        "verify": verification,
        "self_rmsd": self_rmsd,
        "missing_2re9": miss,
        "intra": {"A": intra_a, "B": intra_b},
        "unresolved_epi": unresolved_epi,
    }, indent=2, default=str))


def write_audit(analysis: dict) -> None:
    recs = {r["pdb_id"]: r for r in analysis["catalog"]}
    dec = analysis["decision"]
    lines = []
    lines.append("# TL1A / TNFSF15（O95150）PDB 筛选与设计靶点锁定")
    lines.append("")
    lines.append("设计对象是人 TL1A 可溶 TNF 同源结构域，UniProt O95150 Leu72–Leu251，180 aa。生理状态是非共价同三体。DR3 的配体结合位点在相邻亚基之间的裂隙上；已发布的实验复合物只有 DcR3，没有 DR3 胞外区–TL1A 复合物，也没有临床抗体或纳米抗体复合物。下文数字全部来自本次下载的 PDB、生物组装和 RCSB 条目 JSON，分辨率与 R-free 取 PDB 的 REMARK 2 / REMARK 3。")
    lines.append("")
    lines.append("## 1. 检索范围")
    lines.append("")
    lines.append("检索日 2026-11-28。RCSB Search API `https://search.rcsb.org/rcsbsearch/v2/query`。")
    lines.append("")
    ids = ", ".join(dec["uniprot_o95150_ids"] or [])
    lines.append(f"UniProt `O95150` 精确匹配，实验结构 {len(dec['uniprot_o95150_ids'] or [])} 条：{ids}。")
    lines.append(f"全文 `TL1A`：{', '.join(dec['fulltext_TL1A_ids'] or [])}。比 O95150 多出来的 `5YGP`、`5YGS` 是 DR3 死亡结构域，坐标里没有 TL1A。")
    lines.append(f"UniProt `Q93038`（DR3 / TNFRSF25）：{', '.join(dec['dr3_ids'] or [])}。三套都是死亡结构域，不是配体结合区。`5YEV` 标题为鼠源 DR3 死亡结构域，全文 `TL1A` 未命中，本次仍下载核对后排除。")
    lines.append(f"UniProt `O95407`（DcR3）共 {len(dec['dcr3_ids'] or [])} 条：{', '.join(dec['dcr3_ids'] or [])}。其中只有 `3K51` 和 `3MI8` 同时含 O95150，其余是 DcR3 与其他 TNF 配体的复合物，未当作 TL1A 结构下载。")
    lines.append("全文 `TNFSF15` 与标题含 TL1A 的命中都落在上述 O95150 七套之内。全文 `TNF superfamily member 15` 会扫进整个 TNF 超家族，不作为下载条件。")
    neg = dec["negative_searches"]
    zero_names = []
    for key, n in neg.items():
        if n == 0:
            zero_names.append(key.replace("ft_", ""))
    # de-duplicate identical labels produced by hyphen stripping
    seen = []
    for name in zero_names:
        if name not in seen:
            seen.append(name)
    lines.append("下列临床抗体与研发代号的全文检索命中数为 0：" + "、".join(f"`{n}`" for n in seen) + "。截至检索日，RCSB 没有 tulisokibart、duvakitug、RG6631、TEV-48574、PRA023、RVT-3101、PF-06480605、MK-7240 的实验结构。")
    lines.append(f"计算模型 {', '.join(dec['computed_model_not_used'] or [])} 不作为设计模板。")
    lines.append("")
    lines.append("## 2. 结构目录")
    lines.append("")
    lines.append("宿主都写在聚合物实体上。TL1A 链的表达宿主是大肠杆菌，DcR3 是果蝇细胞。大肠杆菌产物没有 N-连接糖。生物组装寡聚状态来自 assembly JSON 的 PISA / 作者定义，不对称单位链来自 ATOM 记录。")
    lines.append("")
    lines.append("| PDB | 发布 | 方法 | 分辨率 | R-free | 空间群 | ASU 中 O95150 | 生物组装 | 宿主 | 观察到的 UniProt 范围 | 72–251 残基数 | 突变 | 标签 | 对 2RE9 三体 Cα RMSD | 伙伴（≤4.5 Å 残基数） |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for pdb_id in SCRIPT_PDBS:
        r = recs[pdb_id]
        method = "X-ray" if "X-RAY" in (r["method"] or "") else (r["method"] or "")
        rmsd = "" if r["rmsd_trimer"] is None else f"{r['rmsd_trimer']:.3f} ({r['rmsd_trimer_n']} Cα)"
        if not r["bio_o95150_chains"]:
            rmsd = "—"
        partner = r["partners"] or "—"
        lines.append(
            f"| {pdb_id} | {r['release_date']} | {method} | {r['resolution_A']:.2f} | {r['r_free']:.3f} | {r['space_group']} | "
            f"{r['asu_o95150_chains'] or '—'} | {r['bio_oligomer']} {r['bio_symmetry']} {r['bio_stoichiometry']} | {r['host'] or '—'} | "
            f"{r['span'] or '—'} | {r['n_observed'] or '—'} | {r['mutations'] or '无'} | {r['tags'] or '无'} | {rmsd} | {partner} |"
        )
    lines.append("")
    lines.append("Cα RMSD 把生物组装里的 TL1A 三体叠到 `2RE9` 链 A、B、C，取三种循环置换加两种链交换共 6 种对应中的最小值，公共 UniProt 位点的 Cα。原聚体列在 `rcsb_catalog.tsv`，是任意一条 TL1A 链对 `2RE9` 链 A 的最小 Cα RMSD。")
    lines.append("")
    lines.append("## 3. 为什么坐标模板锁定 2RE9")
    lines.append("")
    r9 = recs["2RE9"]
    asym = analysis["ref_2re9_chain_asymmetry_ca_rmsd_to_chainA"]
    lines.append(f"`2RE9` 是官方参考结构，也是本次排序的第一名。排序先要求含 O95150，再依次偏好无突变、不对称单位里已经是三体、更高分辨率、更低 R-free、更多可见残基。`2RE9`：无突变，ASU 链 A/B/C 就是生物三体（C3，A3，组装操作是恒等变换），分辨率 {r9['resolution_A']:.2f} Å，R-free {r9['r_free']:.3f}，每条链在 Leu72–Leu251 内可见 {r9['n_observed']} 个残基，平均 Cα B-factor {r9['mean_ca_bfactor']:.2f}，altloc 残基数 {r9['n_altloc_residues']}。空间群 {r9['space_group']}。发布日期 {r9['release_date']}。链 B、链 C 对链 A 的 Cα RMSD 分别是 {asym['B']} Å 和 {asym['C']} Å，三体在晶体里不是严格的数学对称。")
    lines.append("")
    lines.append(
        f"N 端表达标签是单个 Gly（实体序列第 1 位，RCSB artifact），不在 Leu72–Leu251 内，清洗时删除。"
        f"可见区间是 UniProt {r9['span']}。"
        f"N 端缺失 {r9['missing_n'] or '无'}。"
        f"C 端{'无缺失' if not r9['missing_c'] else '缺失 ' + r9['missing_c']}。"
        f"内部断裂{'无' if not r9['missing_internal'] else '：' + r9['missing_internal']}。"
        "缺坐标的残基都在 N 端，不是结构域内部的断裂环。"
    )
    lines.append("")
    lines.append("其他 TL1A 晶体不替换 `2RE9`：")
    lines.append("")
    lines.append(f"- `2O0O` 序列就是 Leu72–Leu251，无标签、无突变，ASU 也是三体，但分辨率 {recs['2O0O']['resolution_A']:.2f} Å、R-free {recs['2O0O']['r_free']:.3f}，都差于 `2RE9`。三体 Cα RMSD {recs['2O0O']['rmsd_trimer']:.3f} Å。")
    lines.append(f"- `2QE3` 无突变，分辨率 {recs['2QE3']['resolution_A']:.2f} Å，R-free {recs['2QE3']['r_free']:.3f}。ASU 只有一条链，生物三体由晶体对称生成。N 端标签 {recs['2QE3']['tags']}。可见残基 {recs['2QE3']['n_observed']}，少于 `2RE9`。三体 Cα RMSD {recs['2QE3']['rmsd_trimer']:.3f} Å，明显高于其余晶体（约 1.0–1.4 Å），构象差得更远。")
    lines.append(f"- `2RJK` 分辨率 {recs['2RJK']['resolution_A']:.2f} Å，但是 {recs['2RJK']['mutations']}。标签 {recs['2RJK']['tags']}。ASU 为单体。")
    lines.append(f"- `2RJL` 分辨率 {recs['2RJL']['resolution_A']:.2f} Å、R-free {recs['2RJL']['r_free']:.3f}，是七套里分辨率最高的，但序列是 {recs['2RJL']['mutations']}，不能当作野生型骨架。PDB 标题写 C95S/C135S，那是实体序列编号：实体 95 = UniProt 162，实体 135 = UniProt 202。UniProt 95 是 Pro，135 是 Thr。")
    lines.append(f"- `3K51` 是 DcR3–TL1A 复合物，分辨率 {recs['3K51']['resolution_A']:.2f} Å，R-free {recs['3K51']['r_free']:.3f}，TL1A 为 {recs['3K51']['mutations']}，标签 {recs['3K51']['tags']}。ASU 是 1:1，生物组装才是 A3B3 六聚体。用来读表位，不用来做野生型坐标。")
    lines.append(f"- `3MI8` 同样是 DcR3 复合物，分辨率 {recs['3MI8']['resolution_A']:.2f} Å，R-free {recs['3MI8']['r_free']:.3f}，TL1A 为 {recs['3MI8']['mutations']}。作为 `3K51` 表位的独立对照。")
    lines.append("")
    lines.append("`5YEV`、`5YGP`、`5YGS` 的聚合物实体不含 O95150。`5YGS` 是人 TNFRSF25 死亡结构域与麦芽糖结合蛋白（P0AEX9）的融合体，`5YGP` 是同一死亡结构域的 D412E 突变体，`5YEV` 是鼠源 DR3 死亡结构域。它们不提供 DR3 胞外区在 TL1A 裂隙上的接触。")
    lines.append("")
    lines.append("## 4. 三体、二体裂隙、单原聚体")
    lines.append("")
    L = dec["lengths_aa"]
    reason = dec["reason_dimer"]
    lines.append(f"官方序列长度：1 条原聚体 {L['official_protomer']} aa，相邻二体 {L['official_dimer']} aa，三体 {L['official_trimer']} aa。`2RE9` 清洗后实际有坐标的残基数：链 A {L['resolved_chainA']}，链 B {L['resolved_chainB']}，链 C {L['resolved_chainC']}。二体 AB {L['resolved_dimerAB']} aa，三体 {L['resolved_trimer']} aa。")
    lines.append("")
    lines.append("`2RE9` 三条链两两都有重原子接触，所以 A–B、B–C、C–A 都是相邻原聚体，不是跨三体的非接触配对。接触残基数（≤4.5 Å）：")
    lines.append("")
    for pair, counts in reason["all_pair_counts"].items():
        lines.append(f"- {pair[0]} 对 {pair[1]}：{counts['n_first']} 个残基；{pair[1]} 对 {pair[0]}：{counts['n_second']} 个残基。")
    lines.append("")
    lines.append(f"AB 界面残基到链 C 的最近重原子距离是 {reason['chainC_min_heavy_dist_to_AB_interface_residues']} Å。其中 {reason['n_AB_interface_residues_within_4.5A_of_chainC']} 个 AB 界面残基同时落到链 C 的 4.5 Å 内，它们位于三重轴附近，不是整面裂隙。")
    lines.append("")
    lines.append(f"`3K51` 生物组装里每个 DcR3 链接触的 TL1A 链数：{reason['dcr3_3k51_tl1a_chains_per_receptor']}。`3MI8`：{reason['dcr3_3mi8_tl1a_chains_per_receptor']}。每个受体分子跨两条 TL1A 链，不接触第三条。因此一条原聚体删掉了裂隙的一整面；AB 二体保留一个完整的受体裂隙；第三条链是另外两个对称裂隙的组成部分，不构成 AB 裂隙的主体。")
    lines.append("")
    lines.append("三套清洗坐标：")
    lines.append("")
    lines.append("- `tl1a_2re9_trimer_clean.pdb`：链 A+B+C。生物学参照，三个等价裂隙都在。")
    lines.append("- `tl1a_2re9_dimerAB_clean.pdb`：链 A+B。Step 2 的设计靶点。一个完整链间裂隙，原子数约为三体的三分之二。")
    lines.append("- `tl1a_2re9_protomerA_clean.pdb`：只有链 A。用于对照单面几何，不能单独作为裂隙表位的设计靶点。")
    lines.append("")
    lines.append(f"现有 ESMFold2 官方打分脚本把靶点写成一条 `ProteinInput`、结合蛋白写成第二条，并用 `target_len + binder_len` 切分复合物。按 `2RE9` 可见残基计，单原聚体加 40–100 aa 结合蛋白是 {L['esmfold2_complex_protomer_plus_binder_40_100'][0]}–{L['esmfold2_complex_protomer_plus_binder_40_100'][1]} aa；二体是 {L['esmfold2_complex_dimer_plus_binder_40_100'][0]}–{L['esmfold2_complex_dimer_plus_binder_40_100'][1]} aa；三体是 {L['esmfold2_complex_trimer_plus_binder_40_100'][0]}–{L['esmfold2_complex_trimer_plus_binder_40_100'][1]} aa。单链输入可以原样套进现有脚本，但看不到链间裂隙。要评估裂隙结合，复合物输入应是两条靶链加一条结合链，而不是把三条序列首尾粘成一条肽。Boltz-2 同样按多链输入；设计默认用 AB 二体加结合蛋白，三体留作对称性对照。BindCraft 的 `chains` 设为 `A,B`，起始 PDB 用二体清洗文件。Fast-Relax 的输入体积按可见残基 164 / 328 / 492 增长；三套都去掉了水、甘油和镁。本次没有另跑 Fast-Relax 计时。")
    lines.append("")
    lines.append("## 5. 链间界面与 DcR3 表位")
    lines.append("")
    epi = dec["epitope_3k51"]
    cmap = epi["chain_map_to_2re9"] or {}
    cmap_txt = "，".join(f"{src}→{dst}" for src, dst in cmap.items())
    lines.append(f"`3K51` TL1A 三体对 `2RE9` 的 Cα RMSD 是 {epi['trimer_rmsd_to_2re9']} Å（{epi['n_ca']} 个 Cα）。生物组装链到 `2RE9` 链的对应是 {cmap_txt}。接触定义是 TL1A 重原子到 DcR3 重原子 ≤4.5 Å。表位残基号是 UniProt 编号，已转到 `2RE9` 的 A/B 裂隙上。`3K51` 的 TL1A 是 {recs['3K51']['mutations']}，`3MI8` 是 {recs['3MI8']['mutations']}。标题里的 C95S/C135S 是实体序号，不是 UniProt 95/135。")
    lines.append("")
    dis = dec["disulfides_2re9_chainA"]
    if dis:
        bits = "、".join(f"{a}–{b}（SG {d} Å）" for a, b, d in (
            (item["uniprot"][0], item["uniprot"][1], item["sg_distance"]) for item in dis
        ))
        lines.append(f"`2RE9` 链 A 分子内二硫键：{bits}。")
        lines.append("")
    lines.append("每个表位残基在 `2RE9` 上再量到裂隙另一条链、以及到第三条链的最近重原子距离。沟底：到邻链 ≤5.0 Å。裂隙缘：5–8 Å。外围：>8 Å，但仍在 AB 这一侧（到链 C 更远）。括号里两个数字依次是到 DcR3、到邻链的距离（Å）。")
    lines.append("")

    def fmt_hits(hits):
        if not hits:
            return "无"
        return "、".join(
            f"{h['aa']}{h['uniprot']} ({h['min_dist']:.2f}/{h['dist_other_protomer']:.2f})" for h in hits
        )

    lines.append(f"- 沟底，链 A：{fmt_hits(epi['groove_A'])}")
    lines.append(f"- 沟底，链 B：{fmt_hits(epi['groove_B'])}")
    lines.append(f"- 裂隙缘，链 A：{fmt_hits(epi['rim_A'])}")
    lines.append(f"- 裂隙缘，链 B：{fmt_hits(epi['rim_B'])}")
    lines.append(f"- 外围，链 A：{fmt_hits(epi['periphery_A'])}")
    lines.append(f"- 外围，链 B：{fmt_hits(epi['periphery_B'])}")
    lines.append("")
    foot = {h["uniprot"] for h in epi["wall_A"] + epi["wall_B"]}
    cys_hit = [p for p in (162, 202) if p in foot]
    lines.append(
        f"表位残基到链 C 的最近距离是 {epi['min_dist_epitope_to_chainC']} Å，所以这条裂隙不依赖第三条链。"
        + ("Cys162 / Cys202 出现在接触表中。" if cys_hit else "Cys162 和 Cys202 都不在 DcR3 接触表里，二硫键突变不在受体界面上。")
    )
    lines.append("")
    e18 = dec["epitope_3mi8"]
    lines.append(f"`3MI8` 叠到同一 `2RE9` 框架后，链 A 侧 UniProt 位点 {', '.join(map(str, e18['wall_A_uniprot'])) or '无'}；链 B 侧 {', '.join(map(str, e18['wall_B_uniprot'])) or '无'}。与 `3K51` 表位集合的 Jaccard 指数是 {e18['jaccard_vs_3k51']}。三体 Cα RMSD {e18['trimer_rmsd_to_2re9']} Å。")
    unresolved = epi["unresolved_in_2re9"]
    lines.append(f"`3K51` 表位中在 `2RE9` 三条链上都没有坐标的位点：{', '.join(map(str, unresolved)) if unresolved else '无'}。")
    lines.append("")
    inter = dec["interprotomer_not_dcr3"]
    lines.append(f"`2RE9` AB 链间接触里、DcR3 4.5 Å 表位没有覆盖的位点（三体填埋面，不作为结合蛋白主热点）：链 A 对链 B {', '.join(map(str, inter['A_facing_B']))}；链 B 对链 A {', '.join(map(str, inter['B_facing_A']))}。")
    lines.append("")
    lines.append("## 6. N-糖基化")
    lines.append("")
    lines.append("Leu72–Leu251 只有两个 N-X-S/T 序列子（X 不是 Pro）：Asn133–Tyr134–Thr135（NYT）和 Asn229–Val230–Ser231（NVS）。UniProt 全长在这段之外没有其他 N-X-S/T。七套 TL1A 晶体的表达宿主都是大肠杆菌，生物组装的 branched entity 计数为 0。坐标里没有连在 TL1A 上的 NAG / MAN / BMA 或其他糖残基。")
    lines.append("")
    lines.append("`2RE9` 链 A 上这两个天冬酰胺到表位、到相邻链的距离：")
    lines.append("")
    for g in dec["glycan_hazard_2re9_chainA"]:
        if not g.get("resolved_in_2re9"):
            lines.append(f"- Asn{g['uniprot']} {g['motif']}：在 `2RE9` 中无坐标。")
            continue
        lines.append(
            f"- Asn{g['uniprot']} {g['motif']}：到 DcR3 表位最近 Cα {g['dist_to_epitope_CA']} Å，到链 B 最近重原子 {g['dist_to_chainB_heavy']} Å，"
            f"{'该残基本身在 DcR3 4.5 Å 表位内' if g['in_dcr3_epitope'] else '该残基本身不在 DcR3 4.5 Å 表位内'}。"
        )
    lines.append("")
    lines.append("晶体里看不到糖，不表示哺乳动物细胞表达的 TL1A 在这两处不被糖基化。结合蛋白若贴到 Asn133 或 Asn229 的侧链上，需要单独避开糖链体积。从上面的距离判断这两处是否贴着裂隙表位。")
    lines.append("")
    lines.append("## 7. Step 2 建议")
    lines.append("")
    bc = dec["bindcraft"]
    lines.append("Mosaic-Boltz2：靶点用 `tl1a_2re9_dimerAB_clean.pdb` 的链 A 和链 B，序列用 `tl1a_official_wt.fasta`（每条链都是 Leu72–Leu251）。默认热点用沟底；若需要更大的采样面，用沟底加裂隙缘。不要把三体序列串成一条链。三体 PDB 只在需要检查结合蛋白是否误占另外两个对称裂隙时使用。")
    lines.append("")
    lines.append(f"BindCraft：`starting_pdb` = `{bc['starting_pdb']}`，`chains` = `{bc['chains']}`。残基号已经是 UniProt 编号。")
    lines.append("")
    lines.append(f"- 沟底热点（到邻链 ≤5 Å，且到 DcR3 ≤4.5 Å）：`{bc['hotspot_groove_other_protomer_le_5A']}`")
    lines.append(f"- 沟底 + 裂隙缘（到邻链 ≤8 Å）：`{bc['hotspot_groove_plus_rim_le_8A']}`")
    lines.append(f"- DcR3 全接触（≤4.5 Å，含外围环）：`{bc['hotspot_full_le_4.5A']}`")
    lines.append("")
    lines.append("单原聚体 PDB 不作为 BindCraft 或 Boltz-2 的裂隙设计输入。已知抗体表位没有实验坐标，不能把 tulisokibart 或 duvakitug 的接触残基写进热点。")
    lines.append("")
    lines.append("## 8. 清洗文件核对")
    lines.append("")
    ver = dec["verification"]
    lines.append(f"FASTA 长度 {ver['fasta_len']}，首尾残基 {ver['fasta_start_end']}，对应 Leu 与 Leu。清洗 PDB 中每个保留残基的氨基酸与 O95150 一致，残基号等于 UniProt 编号，没有 HETATM。链 A 清洗坐标相对 `2RE9` 链 A 的 Cα RMSD 为 {dec['self_rmsd_clean_chainA_vs_2re9']} Å（{dec['self_rmsd_n']} 个 Cα），只来自残基筛选，没有刚体移动。")
    lines.append("")
    meta_path = OUT / "msa_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        lines.append(
            f"ColabFold MMseqs2（mode=`{meta['mode']}`，ticket `{meta['job_id']}`）已写入单体 `target.a3m`，"
            f"{meta['n_sequences_monomer']} 条序列，查询序列长度 {meta['query_length']}，与 Leu72–Leu251 一致。"
            " `target_dimerAB.a3m` 和 `target_trimer.a3m` 把每一行比对重复 2 次和 3 次。"
            "三条链是同一条序列，不再对融合序列做第二次检索。"
        )
    else:
        lines.append("MSA 文件在 ColabFold 检索完成之后写入 `target.a3m`。")
    lines.append("")
    lines.append("## 9. 输出路径")
    lines.append("")
    for key, path in analysis["files"].items():
        lines.append(f"- {key}：`{path}`")
    lines.append("- 原始 PDB、mmCIF、生物组装 pdb1、条目与实体 JSON：`other_tracks/track05_tl1a/data/pdbs/raw/`")
    lines.append("")
    (OUT / "PDB_SELECTION_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
