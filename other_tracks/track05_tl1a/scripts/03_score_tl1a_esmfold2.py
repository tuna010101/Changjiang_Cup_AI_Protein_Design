#!/usr/bin/env python3
"""Official single-run ESMFold2 ipSAE gate for TL1A cleft minibinders.

Complex input is three chains, not a fused peptide:
  A = O95150 Leu72–Leu251 with the prefetched monomer target.a3m
  B = the same target sequence and MSA
  C = binder, single sequence, no MSA, no template

Inference matches scripts/04b_score_esmfold2_official.py: seed 0, 1 diffusion
sample, num_loops=20, num_sampling_steps=200. ipSAE treats A+B as the target.

After folding, the binder is checked against crystal chain C of the 2RE9 trimer
and against Asn133 / Asn229 (NYT and NVS sequons) on chains A, B, and C.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
HF_CACHE = ROOT / "cache" / "mosaic" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(ROOT / "scripts"))

import gemmi
import numpy as np

from ipsae_utils import compute_ipsae_from_pae, compute_sequence_developability

UNIPROT_START = 72
CHAIN_LEN = 180
FLOOR = {"A": (207, 208, 209, 241), "B": (175, 176, 192)}
RIM = {"A": (124, 156, 157, 158, 207, 208, 209, 239, 240, 241), "B": (175, 176, 192)}
GLYCANS = (133, 229)
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items = []
    name = None
    buf = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items


def read_wt() -> str:
    fasta = TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"
    seq = "".join(ln.strip() for ln in fasta.read_text().splitlines() if ln.strip() and not ln.startswith(">"))
    if len(seq) != CHAIN_LEN:
        raise RuntimeError(f"WT length {len(seq)}")
    return seq


def polymer_residues(chain):
    residues = []
    for res in chain:
        if res.name in AA3:
            residues.append(res)
    return residues


def ca_and_heavy(residues):
    ca = []
    heavy = []
    uniprot = []
    for i, res in enumerate(residues):
        atom_ca = res.find_atom("CA", "\0")
        if atom_ca is None:
            continue
        # Clean 2RE9 uses UniProt numbers. Predicted models are indexed in polymer order.
        uniprot.append(res.seqid.num if res.seqid.num >= UNIPROT_START else UNIPROT_START + i)
        ca.append([atom_ca.pos.x, atom_ca.pos.y, atom_ca.pos.z])
        for atom in res:
            if atom.element.name != "H":
                heavy.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return np.asarray(ca, dtype=np.float64), np.asarray(heavy, dtype=np.float64), uniprot


def kabsch_apply(mobile: np.ndarray, target: np.ndarray):
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    p = mobile - c_m
    q = target - c_t
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ u.T

    def apply(pts: np.ndarray) -> np.ndarray:
        return (pts - c_m) @ rot.T + c_t

    return apply


def min_dist(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    d = a[:, None, :] - b[None, :, :]
    return float(np.sqrt(np.sum(d * d, axis=-1)).min())


def n_close(a: np.ndarray, b: np.ndarray, cutoff: float) -> int:
    if a.size == 0 or b.size == 0:
        return 0
    d = np.sqrt(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1))
    return int((d.min(axis=1) < cutoff).sum())


def load_crystal():
    path = TRACK / "data" / "pdbs" / "tl1a_2re9_trimer_clean.pdb"
    st = gemmi.read_structure(str(path))
    st.remove_ligands_and_waters()
    model = st[0]
    parsed = {}
    for name in ("A", "B", "C"):
        residues = polymer_residues(model[name])
        ca, heavy, uniprot = ca_and_heavy(residues)
        by_u = {}
        heavy_by_u = {}
        cursor = 0
        for res, u in zip(residues, uniprot):
            n_heavy = sum(1 for atom in res if atom.element.name != "H")
            atom_ca = res.find_atom("CA", "\0")
            by_u[u] = np.array([atom_ca.pos.x, atom_ca.pos.y, atom_ca.pos.z], dtype=np.float64)
            heavy_by_u[u] = heavy[cursor:cursor + n_heavy]
            cursor += n_heavy
        parsed[name] = {"ca": ca, "heavy": heavy, "uniprot": uniprot, "ca_u": by_u, "heavy_u": heavy_by_u}
        for g in GLYCANS:
            if g not in by_u:
                raise RuntimeError(f"Crystal chain {name} is missing Asn{g}")
            if model[name][[r.seqid.num for r in residues].index(g)].name != "ASN":
                raise RuntimeError(f"Chain {name} residue {g} is not ASN")
    return path, parsed


def self_check_crystal(crystal) -> None:
    """Align A+B onto itself and confirm chain C maps onto itself."""
    ca_ab = np.concatenate([crystal["A"]["ca"], crystal["B"]["ca"]], axis=0)
    apply = kabsch_apply(ca_ab, ca_ab)
    rmsd = float(np.sqrt(np.mean(np.sum((apply(ca_ab) - ca_ab) ** 2, axis=-1))))
    moved = apply(crystal["C"]["heavy"])
    clash = min_dist(moved, crystal["C"]["heavy"])
    if rmsd > 1e-4:
        raise RuntimeError(f"Crystal self-alignment RMSD {rmsd}")
    if not np.isfinite(clash) or clash > 0.05:
        raise RuntimeError(f"Chain C self-distance after alignment is {clash}")
    print(f"[geometry] crystal self-check RMSD={rmsd:.2e} chainC min={clash:.2e} A", flush=True)


def contacts_10a(target_ca_by_u, binder_ca, sites) -> int:
    if binder_ca.size == 0:
        return 0
    n = 0
    for u in sites:
        if u not in target_ca_by_u:
            continue
        d = np.linalg.norm(binder_ca - target_ca_by_u[u], axis=-1).min()
        if d <= 10.0:
            n += 1
    return n


def geometry_vs_trimer(pred_st, binder_len_expected: int, crystal) -> dict:
    chains = {}
    for chain in pred_st[0]:
        residues = polymer_residues(chain)
        if not residues:
            continue
        seq = "".join(AA3[r.name] for r in residues)
        ca, heavy, uniprot = ca_and_heavy(residues)
        # Predicted polymers are ordered N-to-C from Leu72 when the sequence matches WT.
        if seq.startswith("LKGQ") and len(seq) == CHAIN_LEN:
            uniprot = [UNIPROT_START + i for i in range(len(residues))]
            ca_u = {u: ca[i] for i, u in enumerate(uniprot)}
        else:
            ca_u = {u: ca[i] for i, u in enumerate(uniprot)}
        chains[chain.name] = {"seq": seq, "ca": ca, "heavy": heavy, "ca_u": ca_u, "uniprot": uniprot}

    targets = [(name, rec) for name, rec in chains.items() if rec["seq"].startswith("LKGQ") and len(rec["seq"]) == CHAIN_LEN]
    binders = [(name, rec) for name, rec in chains.items() if name not in {n for n, _ in targets}]
    out = {
        "n_floor_ca_contacts_10A": 0,
        "n_rim_ca_contacts_10A": 0,
        "min_glycan_heavy_model_A": None,
        "align_rmsd_AB": None,
        "min_chainC_heavy_A": None,
        "n_chainC_clash_2p2": 0,
        "min_glycan_heavy_crystal_A": None,
    }
    if len(targets) < 2 or len(binders) != 1:
        out["geometry_note"] = f"chain parse targets={len(targets)} binders={len(binders)}"
        return out
    # Names A then B when present; otherwise polymer order.
    targets.sort(key=lambda item: (item[0] != "A", item[0] != "B", item[0]))
    (name_a, rec_a), (name_b, rec_b) = targets[:2]
    _bname, binder = binders[0]
    if binder["ca"].shape[0] != binder_len_expected:
        out["geometry_note"] = f"binder CA {binder['ca'].shape[0]} != {binder_len_expected}"

    floor_n = contacts_10a(rec_a["ca_u"], binder["ca"], FLOOR["A"]) + contacts_10a(rec_b["ca_u"], binder["ca"], FLOOR["B"])
    rim_n = contacts_10a(rec_a["ca_u"], binder["ca"], RIM["A"]) + contacts_10a(rec_b["ca_u"], binder["ca"], RIM["B"])
    out["n_floor_ca_contacts_10A"] = floor_n
    out["n_rim_ca_contacts_10A"] = rim_n

    gly_model = []
    for rec in (rec_a, rec_b):
        for g in GLYCANS:
            if g not in rec["ca_u"]:
                continue
            # CA distance is a lower bound; heavy-atom min is recorded below when atoms exist.
            gly_model.append(float(np.linalg.norm(binder["ca"] - rec["ca_u"][g], axis=-1).min()))
    # Heavy atoms of predicted Asn: rebuild from residues if CA-only was stored.
    # ca_and_heavy already dropped non-CA from ca_u. Recompute Asn heavy from the structure.
    gly_heavy_model = []
    for chain_name, _rec in ((name_a, rec_a), (name_b, rec_b)):
        chain = pred_st[0][chain_name]
        residues = polymer_residues(chain)
        for i, res in enumerate(residues):
            u = UNIPROT_START + i
            if u not in GLYCANS:
                continue
            atoms = np.array(
                [[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"],
                dtype=np.float64,
            )
            if atoms.size and binder["heavy"].size:
                gly_heavy_model.append(min_dist(binder["heavy"], atoms))
    if gly_heavy_model:
        out["min_glycan_heavy_model_A"] = round(min(gly_heavy_model), 2)
    elif gly_model:
        out["min_glycan_heavy_model_A"] = round(min(gly_model), 2)

    # Map predicted A+B (observed 88–251) onto the crystal dimer, then place the binder on chain C.
    def common_ca(rec, crystal_chain):
        pred_pts = []
        xtal_pts = []
        for u, xyz in rec["ca_u"].items():
            if u in crystal_chain["ca_u"]:
                pred_pts.append(xyz)
                xtal_pts.append(crystal_chain["ca_u"][u])
        return np.asarray(pred_pts), np.asarray(xtal_pts)

    pa, xa = common_ca(rec_a, crystal["A"])
    pb, xb = common_ca(rec_b, crystal["B"])
    if pa.shape[0] < 50 or pb.shape[0] < 50:
        out["geometry_note"] = "too few common CA atoms to align onto 2RE9"
        return out
    mobile = np.concatenate([pa, pb], axis=0)
    target = np.concatenate([xa, xb], axis=0)
    apply = kabsch_apply(mobile, target)
    aligned = apply(mobile)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    binder_h = apply(binder["heavy"])
    out["align_rmsd_AB"] = round(rmsd, 3)
    out["min_chainC_heavy_A"] = round(min_dist(binder_h, crystal["C"]["heavy"]), 2)
    out["n_chainC_clash_2p2"] = n_close(binder_h, crystal["C"]["heavy"], 2.2)
    gly_xtal = []
    for chain_name in ("A", "B", "C"):
        for g in GLYCANS:
            atoms = crystal[chain_name]["heavy_u"].get(g)
            if atoms is not None and len(atoms):
                gly_xtal.append(min_dist(binder_h, atoms))
    if gly_xtal:
        out["min_glycan_heavy_crystal_A"] = round(min(gly_xtal), 2)
    return out


def binder_chain_sequence(pdb_path: Path, chain_id: str = "B") -> str:
    """CA sequence of one chain. BindCraft writes the merged target as A and the binder as B."""
    residues = {}
    for line in pdb_path.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA" or line[21] != chain_id:
            continue
        residues[int(line[22:26])] = AA3.get(line[17:20].strip(), "X")
    return "".join(residues[k] for k in sorted(residues))


def collect_candidates(mosaic_fasta: Path, bindcraft_dir: Path) -> list[tuple[str, str, str]]:
    rows = []
    seen_seq = set()
    seen_id = set()

    def add(design_id: str, seq: str, origin: str):
        design_id = design_id.strip().split()[0].replace("/", "_")
        seq = "".join(seq.split()).upper()
        if not design_id or not seq or design_id in seen_id or seq in seen_seq:
            return
        if "C" in seq or not 40 <= len(seq) <= 100:
            return
        if any(aa not in "ARNDCQEGHILKMFPSTWYV" for aa in seq):
            return
        seen_id.add(design_id)
        seen_seq.add(seq)
        rows.append((design_id, seq, origin))

    if mosaic_fasta.is_file():
        for design_id, seq in read_fasta(mosaic_fasta):
            add(design_id, seq, "mosaic_boltz2")
    if bindcraft_dir.is_dir():
        for csv_name, origin in (
            ("mpnn_design_stats.csv", "bindcraft_mpnn"),
            ("trajectory_stats.csv", "bindcraft_trajectory"),
            ("final_design_stats.csv", "bindcraft_accepted"),
        ):
            path = bindcraft_dir / csv_name
            if not path.is_file():
                continue
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    add(row.get("Design") or "", row.get("Sequence") or "", origin)
        seq_dir = bindcraft_dir / "MPNN" / "Sequences"
        if seq_dir.is_dir():
            for path in sorted(seq_dir.glob("*.fasta")):
                for design_id, seq in read_fasta(path):
                    add(design_id, seq, "bindcraft_mpnn_fasta")
        # The 25 min cap can kill BindCraft after a successful trajectory and before
        # mpnn_design_stats.csv is written. The hallucination PDB is still a raw design.
        for pdb_path in sorted((bindcraft_dir / "Trajectory").rglob("*.pdb")):
            origin = (
                "bindcraft_trajectory_lowconf"
                if "LowConfidence" in pdb_path.parts
                else "bindcraft_trajectory"
            )
            add(pdb_path.stem, binder_chain_sequence(pdb_path, "B"), origin)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: float(r.get("esmfold2_ipsae_max") or 0.0), reverse=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mosaic_fasta", default=str(TRACK / "runs/01_generation/mosaic_boltz2/designs.fasta"))
    ap.add_argument("--bindcraft_dir", default=str(TRACK / "runs/01_generation/bindcraft"))
    ap.add_argument("--out_dir", default=str(TRACK / "runs/02_esmfold2_official"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self_check_only", action="store_true")
    args = ap.parse_args()

    _crystal_path, crystal = load_crystal()
    self_check_crystal(crystal)
    if args.self_check_only:
        print("[geometry] self-check only, model not loaded.", flush=True)
        return

    import torch
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        ProteinInput,
        StructurePredictionInput,
    )
    from esm.utils.msa import MSA

    assert torch.cuda.is_available(), "CUDA not available in esmfold2_uv"
    print(f"[esmfold2-official] Device: {torch.cuda.get_device_name(0)} | torch {torch.__version__}", flush=True)

    wt = read_wt()
    a3m = TRACK / "data" / "pdbs" / "target.a3m"
    target_msa = MSA.from_a3m(path=str(a3m), remove_insertions=True, max_sequences=8192)
    if target_msa.sequences[0].replace("-", "") != wt and wt not in target_msa.sequences[0].replace("-", ""):
        # MSA.from_a3m keeps the query as the first sequence. Insertions are already removed.
        query = target_msa.sequences[0].replace("-", "")
        if query != wt:
            raise RuntimeError(f"target.a3m query length {len(query)} does not match WT")
    print(f"[esmfold2-official] MSA seqs={len(target_msa.sequences)} target_chain={CHAIN_LEN} dimer={2 * CHAIN_LEN}", flush=True)

    candidates = collect_candidates(Path(args.mosaic_fasta), Path(args.bindcraft_dir))
    print(f"[esmfold2-official] unique 0-Cys 40–100 aa candidates: {len(candidates)}", flush=True)
    if not candidates:
        raise SystemExit("No candidates to score")

    out_dir = Path(args.out_dir)
    struct_dir = out_dir / "structures"
    json_dir = out_dir / "metrics"
    struct_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = out_dir / "candidates.fasta"
    with fasta_path.open("w") as handle:
        for design_id, seq, origin in candidates:
            handle.write(f">{design_id} origin={origin}\n{seq}\n")

    results = {}
    todo = []
    for design_id, seq, origin in candidates:
        jf = json_dir / f"{design_id}.json"
        if jf.exists():
            results[design_id] = json.loads(jf.read_text())
        else:
            todo.append((design_id, seq, origin))
    print(f"[esmfold2-official] cached={len(results)} todo={len(todo)} seed={args.seed}", flush=True)

    csv_path = out_dir / "esmfold2_official_scores.csv"

    def dump_csv():
        rows = []
        for design_id, seq, origin in candidates:
            if design_id not in results:
                continue
            dev = compute_sequence_developability(seq)
            rec = results[design_id]
            row = {"design_id": design_id, "origin": origin, "sequence": seq, **dev}
            for key, value in rec.items():
                if key in ("design_id", "model", "origin"):
                    continue
                row[f"esmfold2_{key}" if not key.startswith("esmfold2_") else key] = value
            rows.append(row)
        write_csv(csv_path, rows)

    if todo:
        t0 = time.time()
        model = EsmFold2Model.from_pretrained(
            "biohub/ESMFold2",
            cache_dir=str(HF_CACHE),
            device="cuda",
            esmc_precision="bf16",
            local_files_only=True,
        ).eval()
        try:
            model.set_kernel_backend("fused")
            print("[esmfold2-official] Kernel backend: fused", flush=True)
        except Exception as exc:
            print(f"[esmfold2-official] Falling back to reference backend ({exc})", flush=True)
            model.set_kernel_backend(None)
        print(
            f"[esmfold2-official] Loaded in {time.time() - t0:.1f}s | "
            f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )
        ccd_candidates = sorted((HF_CACHE / "models--biohub--ESMFold2" / "snapshots").glob("*/ccd.pkl"))
        ccd_dir = ccd_candidates[0].parent if ccd_candidates else None
        builder = ESMFold2InputBuilder(ccd_cache=ccd_dir)
        target_len = 2 * CHAIN_LEN

        for idx, (design_id, bseq, origin) in enumerate(todo, 1):
            ts = time.time()
            b_len = len(bseq)
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=wt, msa=target_msa),
                    ProteinInput(id="B", sequence=wt, msa=target_msa),
                    ProteinInput(id="C", sequence=bseq, msa=None),
                ]
            )
            res = builder.fold(
                model,
                spi,
                num_loops=20,
                num_sampling_steps=200,
                num_diffusion_samples=1,
                seed=args.seed,
                complex_id=design_id,
            )
            pae = res.pae.detach().cpu().float().numpy()
            if pae.ndim == 3:
                pae = pae[0]
            plddt = res.plddt.detach().cpu().float().numpy()
            if plddt.ndim == 2:
                plddt = plddt[0]
            if float(plddt.max()) <= 1.5:
                plddt = plddt * 100.0
            iptm = float(res.iptm) if res.iptm is not None else 0.0
            ptm = float(res.ptm) if res.ptm is not None else 0.0
            ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=b_len, target_first=True)

            cif_path = struct_dir / f"{design_id}.cif"
            pdb_path = struct_dir / f"{design_id}.pdb"
            cif_str = res.complex.to_mmcif_string() if hasattr(res.complex, "to_mmcif_string") else res.complex.to_mmcif()
            cif_path.write_text(cif_str)
            pred_st = gemmi.read_structure(str(cif_path))
            pred_st.write_pdb(str(pdb_path))
            geom = geometry_vs_trimer(pred_st, b_len, crystal)

            rec = {
                "design_id": design_id,
                "origin": origin,
                "model": "esmfold2",
                "target_chains": "A+B",
                "elapsed_sec": round(time.time() - ts, 2),
                "iptm": round(iptm, 4),
                "ptm": round(ptm, 4),
                "ipsae_max": round(ipsae["ipsae_max"], 4),
                "ipsae_b2t": round(ipsae["ipsae_binder_to_target"], 4),
                "ipsae_t2b": round(ipsae["ipsae_target_to_binder"], 4),
                "ipsae_d0chn_max": round(ipsae["ipsae_d0chn_max"], 4),
                "pae_inter": round(ipsae["pae_interaction"], 3),
                "pae_top50": round(ipsae["pae_interface_top50"], 3),
                "plddt_target": round(float(plddt[:target_len].mean()), 2),
                "plddt_binder": round(float(plddt[target_len:].mean()), 2),
                **geom,
            }
            (json_dir / f"{design_id}.json").write_text(json.dumps(rec, indent=2))
            results[design_id] = rec
            dump_csv()
            print(
                f"[esmfold2] ({idx}/{len(todo)}) {design_id} L={b_len} origin={origin} | "
                f"ipSAE={rec['ipsae_max']:.3f} ipTM={rec['iptm']:.3f} pLDDT_b={rec['plddt_binder']:.1f} | "
                f"floor={rec['n_floor_ca_contacts_10A']} chainC={rec['min_chainC_heavy_A']} "
                f"gly={rec['min_glycan_heavy_model_A']} | {rec['elapsed_sec']:.1f}s",
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    dump_csv()
    scored = [results[cid] for cid, _seq, _origin in candidates if cid in results]
    scored.sort(key=lambda r: r["ipsae_max"], reverse=True)
    n = len(scored)
    print(f"[DONE] scored={n} csv={csv_path}", flush=True)
    for thr in (0.50, 0.60, 0.70):
        k = sum(r["ipsae_max"] >= thr for r in scored)
        print(f"[pass] ipSAE>={thr:.2f}: {k}/{n}", flush=True)
    for rank, rec in enumerate(scored[:8], 1):
        print(
            f"[top] {rank:02d} {rec['design_id']} ipSAE={rec['ipsae_max']:.3f} "
            f"ipTM={rec['iptm']:.3f} pLDDT={rec['plddt_binder']:.1f} "
            f"chainC={rec['min_chainC_heavy_A']} gly={rec['min_glycan_heavy_model_A']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
