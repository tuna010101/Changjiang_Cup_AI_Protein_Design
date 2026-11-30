#!/usr/bin/env python3
"""CPU-only preparation of canonical two-chain complex PDBs for explicit-solvent MD.

Reads cluster representatives and Blind-42 labels. Writes PDBs and a manifest.
Never prints amino-acid sequences and never touches a GPU.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBIO, Atom, Chain, Model, Residue, Structure

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
MANIFEST_51 = PORT / "manifest_51.tsv"
GT_CSV = ROOT / "data/benchmark/blind_42_ground_truth.csv"
OUT_DIR = PORT / "p1_md_openmm"
INPUT_DIR = OUT_DIR / "inputs"
OUT_MANIFEST = OUT_DIR / "md_manifest.tsv"

# Named independent-cluster representatives that cover the three-tier core.
# Order follows the portfolio priority list (cluster 1, then 2, then 6, ...).
NAMED_CLUSTERS = [
    1, 2, 6, 42, 47, 24, 45, 26, 10, 17, 21, 178, 38, 203, 90, 44, 171, 41, 211, 74, 145, 105,
]
N_FOLLOWON = 6
N_PORTFOLIO = len(NAMED_CLUSTERS) + N_FOLLOWON  # 28

HOTSPOT_EXPECT = {58: "VAL", 80: "LEU", 139: "TYR"}
TARGET_LEN = 219

AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC",
}


def _die(msg: str) -> None:
    print(f"[MD-INPUT] ERROR {msg}", file=sys.stderr)
    raise SystemExit(1)


def select_portfolio(man: pd.DataFrame) -> pd.DataFrame:
    """22 named cores, then the next 6 manifest-ranked high-consensus clusters."""
    man = man.copy()
    man["cluster_id"] = man["cluster_id"].astype(int)
    by_c = {int(r.cluster_id): r for _, r in man.iterrows()}
    missing = [c for c in NAMED_CLUSTERS if c not in by_c]
    if missing:
        _die(f"named clusters missing from manifest_51: {missing}")

    rows = []
    seen = set()
    for c in NAMED_CLUSTERS:
        rec = by_c[c].to_dict()
        rec["group"] = "portfolio_core"
        rec["selection"] = "named_core"
        rows.append(rec)
        seen.add(c)

    # manifest_51 is already ranked by esmfold2_ipsae, then Chai.
    # "后续 6 个强高共识簇" = the next six reps in that ranking.
    for _, r in man.iterrows():
        c = int(r.cluster_id)
        if c in seen:
            continue
        rec = r.to_dict()
        rec["group"] = "portfolio_high_consensus"
        rec["selection"] = "followon_ipsae_rank"
        rows.append(rec)
        seen.add(c)
        if sum(1 for x in rows if x["group"] == "portfolio_high_consensus") >= N_FOLLOWON:
            break
    if len(rows) != N_PORTFOLIO:
        _die(f"expected {N_PORTFOLIO} portfolio reps, got {len(rows)}")
    out = pd.DataFrame(rows)
    out["priority_order"] = np.arange(1, len(out) + 1)
    return out


def _structure_candidates(design_id: str) -> list[Path]:
    names = [
        ROOT / "runs/blind_42/esmfold2/structures" / f"{design_id}.cif",
        ROOT / "runs/blind_42/boltz2/structures" / f"{design_id}.cif",
        ROOT / "runs/blind_42/protenix/structures" / f"{design_id}.cif",
        ROOT / "runs/literature_ipsae_repro/esmfold2/structures" / f"{design_id}.cif",
        ROOT / "runs/esmfold2_experimental_labeled/esmfold2/structures" / f"{design_id}.cif",
        ROOT / "runs/blind_42/pyrosetta_protenix_relaxed/relaxed" / f"{design_id}.pdb",
    ]
    return [p for p in names if p.is_file()]


def select_blind42() -> pd.DataFrame:
    gt = pd.read_csv(GT_CSV, usecols=lambda c: c != "sequence")
    gt["design_id"] = gt["design_id"].astype(str)
    gt["adaptyv_binder"] = gt["adaptyv_binder"].astype(str)
    rows = []
    strong = gt.loc[gt["adaptyv_binder"] == "strong"].copy()
    strong = strong.loc[np.isfinite(strong["adaptyv_kd_nM"].astype(float))]
    strong = strong.sort_values(["adaptyv_kd_nM", "design_id"], ascending=[True, True])
    picked_s = []
    for _, r in strong.iterrows():
        hits = _structure_candidates(r.design_id)
        if not hits:
            continue
        picked_s.append((r, hits[0]))
        if len(picked_s) == 3:
            break
    if len(picked_s) != 3:
        _die(f"need 3 Blind-42 strong complexes with structures, found {len(picked_s)}")

    none = gt.loc[(gt["adaptyv_binder"] == "none") & (gt["orig_binder"] == True)].copy()
    none = none.sort_values(["length", "design_id"], ascending=[True, True])
    located = []
    for _, r in none.iterrows():
        hits = _structure_candidates(str(r.design_id))
        if hits:
            located.append((r, hits[0]))
    if len(located) < 3:
        _die(f"need 3 Blind-42 none complexes with structures, found {len(located)}")
    # Shortest, median, longest among orig_binder static negatives.
    mid = (len(located) - 1) // 2
    picked_n = [located[0], located[mid], located[-1]]
    # De-duplicate if the set is tiny.
    uniq = []
    seen = set()
    for item in picked_n:
        did = str(item[0].design_id)
        if did in seen:
            continue
        seen.add(did)
        uniq.append(item)
    if len(uniq) < 3:
        for item in located:
            did = str(item[0].design_id)
            if did in seen:
                continue
            seen.add(did)
            uniq.append(item)
            if len(uniq) == 3:
                break
    if len(uniq) != 3:
        _die("could not pick 3 distinct Blind-42 none controls")

    for r, path in picked_s:
        rows.append(_blind_row(r, path, "blind42_strong"))
    for r, path in uniq:
        rows.append(_blind_row(r, path, "blind42_none"))
    return pd.DataFrame(rows)


def _blind_row(r: pd.Series, path: Path, group: str) -> dict:
    return {
        "design_id": str(r.design_id),
        "group": group,
        "cluster_id": "",
        "route": "Blind-42",
        "length": int(r.length),
        "esmfold2_ipsae": "",
        "v4_min4_with_chai": "",
        "adaptyv_binder": str(r.adaptyv_binder),
        "adaptyv_kd_nM": r.adaptyv_kd_nM if pd.notna(r.adaptyv_kd_nM) else "",
        "selection": "wetlab_control",
        "source_structure": str(path),
    }


def resolve_portfolio_source(row: pd.Series) -> Path:
    primary = Path(str(row["v4_esm_cif"])) if pd.notna(row.get("v4_esm_cif")) else None
    if primary is not None and primary.is_file():
        return primary
    did = str(row["design_id"])
    fallbacks = list(PORT.glob(f"p1_esm_*/esmfold2/structures/{did}.cif"))
    fallbacks += list((ROOT / "runs").glob(f"esmfold2_*/esmfold2/structures/{did}.cif"))
    for p in fallbacks:
        if p.is_file():
            return p
    _die(f"missing ESMFold2 CIF for {did}")
    raise AssertionError


def _fullname(atom_name: str) -> str:
    name = atom_name.strip()
    if len(name) >= 4:
        return name[:4]
    return f" {name:<3}"[:4]


def read_complex_atoms(path: Path) -> dict[str, list[tuple]]:
    """Return chain -> list of (resseq, resname, atom_name, element, xyz, b, occ)."""
    if path.suffix.lower() == ".pdb":
        return _read_pdb_atoms(path)
    return _read_cif_atoms(path)


def _read_cif_atoms(path: Path) -> dict[str, list[tuple]]:
    cols: list[str] = []
    in_atom = False
    chains: dict[str, list[tuple]] = {}
    seen = set()
    for raw in path.read_text(errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split(".", 1)[1].strip())
            continue
        if not in_atom:
            continue
        if s.startswith("#") or s.startswith("loop_"):
            if cols:
                break
            continue
        if not (s.startswith("ATOM") or s.startswith("HETATM")):
            if cols and s and not s.startswith("_"):
                break
            continue
        toks = s.split()
        if len(toks) < len(cols):
            continue
        row = dict(zip(cols, toks))
        if row.get("group_PDB") != "ATOM":
            continue
        model = row.get("pdbx_PDB_model_num", "1")
        if model not in ("1", ".", "?"):
            continue
        alt = row.get("label_alt_id", ".")
        if alt not in (".", "?", "A"):
            continue
        element = (row.get("type_symbol") or "").strip().upper()
        if element in ("H", "D"):
            continue
        atom = row.get("label_atom_id") or row.get("auth_atom_id")
        resname = (row.get("label_comp_id") or row.get("auth_comp_id") or "").upper()
        if resname not in AA3:
            continue
        chain = row.get("auth_asym_id") or row.get("label_asym_id") or "A"
        if chain in (".", "?"):
            chain = row.get("label_asym_id") or "A"
        seq_s = row.get("label_seq_id") or row.get("auth_seq_id") or "0"
        if seq_s in (".", "?"):
            seq_s = row.get("auth_seq_id") or "0"
        resseq = int(seq_s)
        key = (chain, resseq, atom, alt)
        if key in seen:
            continue
        seen.add(key)
        xyz = np.array([float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])], dtype=np.float64)
        try:
            b = float(row.get("B_iso_or_equiv", "0") or 0)
        except ValueError:
            b = 0.0
        try:
            occ = float(row.get("occupancy", "1") or 1)
        except ValueError:
            occ = 1.0
        chains.setdefault(chain, []).append((resseq, resname, atom, element or atom[0], xyz, b, occ))
    return chains


def _read_pdb_atoms(path: Path) -> dict[str, list[tuple]]:
    chains: dict[str, list[tuple]] = {}
    seen = set()
    for raw in path.read_text(errors="replace").splitlines():
        if not raw.startswith("ATOM"):
            continue
        alt = raw[16] if len(raw) > 16 else " "
        if alt not in (" ", "A"):
            continue
        atom = raw[12:16].strip()
        resname = raw[17:20].strip().upper()
        if resname not in AA3:
            continue
        chain = raw[21].strip() or "A"
        resseq = int(raw[22:26])
        element = raw[76:78].strip().upper() if len(raw) >= 78 else ""
        if element in ("H", "D") or atom.startswith("H"):
            continue
        key = (chain, resseq, atom)
        if key in seen:
            continue
        seen.add(key)
        xyz = np.array([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])], dtype=np.float64)
        try:
            occ = float(raw[54:60])
        except ValueError:
            occ = 1.0
        try:
            b = float(raw[60:66])
        except ValueError:
            b = 0.0
        if not element:
            element = atom[0]
        chains.setdefault(chain, []).append((resseq, resname, atom, element, xyz, b, occ))
    return chains


def _chain_residue_table(atoms: list[tuple]) -> list[tuple[int, str]]:
    order = []
    seen = set()
    for resseq, resname, *_ in atoms:
        if resseq in seen:
            continue
        seen.add(resseq)
        order.append((resseq, resname))
    return order


def assign_chains(raw: dict[str, list[tuple]]) -> tuple[list[tuple], list[tuple]]:
    """Chain A is the 219-residue IL-7Rα, chain B is the binder."""
    scored = []
    for cid, atoms in raw.items():
        residues = _chain_residue_table(atoms)
        scored.append((cid, atoms, residues))
    target = [x for x in scored if len(x[2]) == TARGET_LEN]
    if len(target) != 1:
        lengths = {cid: len(res) for cid, _, res in scored}
        _die(f"expected one {TARGET_LEN}-residue receptor chain, found {lengths}")
    receptor = target[0]
    binders = [x for x in scored if x[0] != receptor[0] and len(x[2]) >= 40]
    if len(binders) != 1:
        lengths = {cid: len(res) for cid, _, res in scored}
        _die(f"expected one binder chain, found {lengths}")
    # Receptor residue numbers must be 1..219 so epitope ids 17..209 / 58 / 80 / 139 match.
    rec_ids = [r[0] for r in receptor[2]]
    if rec_ids != list(range(1, TARGET_LEN + 1)):
        _die(f"receptor residue ids are not 1..{TARGET_LEN}")
    hot = {rseq: rname for rseq, rname in receptor[2]}
    for resseq, expect in HOTSPOT_EXPECT.items():
        got = hot.get(resseq)
        if got != expect:
            _die(f"hotspot {resseq} resname {got} != {expect}")
    return receptor[1], binders[0][1]


def write_two_chain_pdb(path: Path, receptor_atoms: list[tuple], binder_atoms: list[tuple]) -> tuple[int, int]:
    structure = Structure.Structure("complex")
    model = Model.Model(0)
    structure.add(model)
    serial = 1
    lengths = []
    for chain_id, atoms in (("A", receptor_atoms), ("B", binder_atoms)):
        chain = Chain.Chain(chain_id)
        model.add(chain)
        res_order = []
        buckets: dict[int, list[tuple]] = {}
        for item in atoms:
            resseq = item[0]
            if resseq not in buckets:
                res_order.append(resseq)
                buckets[resseq] = []
            buckets[resseq].append(item)
        for resseq in res_order:
            resname = buckets[resseq][0][1]
            residue = Residue.Residue((" ", resseq, " "), resname, " ")
            chain.add(residue)
            for _resseq, _resname, atom_name, element, xyz, b, occ in buckets[resseq]:
                atom = Atom.Atom(
                    atom_name,
                    xyz.astype(np.float64),
                    float(b),
                    float(occ),
                    " ",
                    _fullname(atom_name),
                    serial,
                    element.upper()[:2] if element else atom_name[0],
                )
                residue.add(atom)
                serial += 1
        lengths.append(len(res_order))
    path.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path))
    return lengths[0], lengths[1]


def _looks_like_sequence(value: str) -> bool:
    if len(value) < 40:
        return False
    letters = [ch for ch in value if ch.isalpha()]
    if len(letters) < 40 or len(letters) / len(value) < 0.95:
        return False
    return set("".join(letters).upper()) <= set("ACDEFGHIKLMNPQRSTVWY")


def assert_manifest_has_no_sequence(path: Path) -> None:
    text = path.read_text()
    if "sequence" in text.splitlines()[0].lower():
        _die("manifest header contains a sequence column")
    for line in text.splitlines()[1:]:
        for cell in line.split("\t"):
            if _looks_like_sequence(cell):
                _die("manifest cell looks like a raw sequence; refusing to write it")


def main() -> None:
    if not MANIFEST_51.is_file():
        _die(f"missing {MANIFEST_51}")
    man = pd.read_csv(MANIFEST_51, sep="\t")
    portfolio = select_portfolio(man)
    blind = select_blind42()

    records = []
    n_ok = 0
    for _, row in portfolio.iterrows():
        src = resolve_portfolio_source(row)
        raw = read_complex_atoms(src)
        receptor, binder = assign_chains(raw)
        did = str(row["design_id"])
        dest = INPUT_DIR / f"{did}.pdb"
        n_a, n_b = write_two_chain_pdb(dest, receptor, binder)
        if n_a != TARGET_LEN or n_b != int(row["length"]):
            _die(f"{did} chain lengths {n_a}/{n_b} != {TARGET_LEN}/{int(row['length'])}")
        records.append(
            {
                "priority_order": int(row["priority_order"]),
                "design_id": did,
                "group": row["group"],
                "cluster_id": int(row["cluster_id"]),
                "route": row["route"],
                "length": int(row["length"]),
                "chain_A_residues": n_a,
                "chain_B_residues": n_b,
                "source_structure": str(src),
                "pdb_path": str(dest),
                "esmfold2_ipsae": row["esmfold2_ipsae"],
                "v4_min4_with_chai": row["v4_min4_with_chai"],
                "adaptyv_binder": "",
                "adaptyv_kd_nM": "",
                "selection": row["selection"],
            }
        )
        n_ok += 1

    start = len(records) + 1
    for i, (_, row) in enumerate(blind.iterrows()):
        src = Path(row["source_structure"])
        raw = read_complex_atoms(src)
        receptor, binder = assign_chains(raw)
        did = str(row["design_id"])
        dest = INPUT_DIR / f"{did}.pdb"
        n_a, n_b = write_two_chain_pdb(dest, receptor, binder)
        if n_a != TARGET_LEN or n_b != int(row["length"]):
            _die(f"{did} chain lengths {n_a}/{n_b} != {TARGET_LEN}/{int(row['length'])}")
        records.append(
            {
                "priority_order": start + i,
                "design_id": did,
                "group": row["group"],
                "cluster_id": "",
                "route": "Blind-42",
                "length": int(row["length"]),
                "chain_A_residues": n_a,
                "chain_B_residues": n_b,
                "source_structure": str(src),
                "pdb_path": str(dest),
                "esmfold2_ipsae": "",
                "v4_min4_with_chai": "",
                "adaptyv_binder": row["adaptyv_binder"],
                "adaptyv_kd_nM": row["adaptyv_kd_nM"],
                "selection": row["selection"],
            }
        )
        n_ok += 1

    out = pd.DataFrame(records)
    if out["design_id"].duplicated().any():
        _die("duplicate design_id in MD manifest")
    if len(out) != 34:
        _die(f"expected 34 inputs, got {len(out)}")
    groups = out["group"].value_counts().to_dict()
    expect = {
        "portfolio_core": 22,
        "portfolio_high_consensus": 6,
        "blind42_strong": 3,
        "blind42_none": 3,
    }
    if groups != expect:
        _die(f"group counts {groups} != {expect}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_MANIFEST, sep="\t", index=False)
    assert_manifest_has_no_sequence(OUT_MANIFEST)
    cores = ",".join(str(int(c)) for c in out.loc[out["group"] == "portfolio_core", "cluster_id"])
    follow = ",".join(str(int(c)) for c in out.loc[out["group"] == "portfolio_high_consensus", "cluster_id"])
    print(f"[MD-INPUT] portfolio_core=22 clusters={cores}")
    print(f"[MD-INPUT] portfolio_high_consensus=6 clusters={follow}")
    print(f"[MD-INPUT] blind42_strong=3 blind42_none=3")
    print(f"[MD-INPUT] pdb_files={n_ok} manifest={OUT_MANIFEST}")


if __name__ == "__main__":
    main()
