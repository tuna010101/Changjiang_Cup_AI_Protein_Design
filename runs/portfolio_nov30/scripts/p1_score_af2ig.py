#!/usr/bin/env python3
"""Unified AF2-IG Complex + Monomer Verification for P1 Pool (53 designs).
Uses local BindCraft ColabDesign + AF2 PTM weights (models 1 & 2, 3 recycles)
against WT-corrected target 3DI3_B_WT_I66.pdb (chain B).

Computes per design (resumable):
- Complex AF2 (masked target template): pLDDT, pTM, i_pTM, pAE (Å), i_pAE (Å), binder_pLDDT
- Monomer AF2 (binder alone, no template): mono_pLDDT, mono_pTM, mono_pAE (Å), Rg (Å)
- Structural consistency:
  * af2_mono_vs_cplx_binder_rmsd (Kabsch CA RMSD of binder monomer vs AF2 complex)
  * af2_vs_esm_binder_rmsd (direct Kabsch CA RMSD of AF2 binder vs ESMFold2 binder)
  * af2_vs_esm_target_aligned_binder_rmsd (Kabsch align target 193 CA, measure binder CA RMSD)
  * af2_epitope_contacts_5A (heavy-atom or CA<=8A contact count on IL-7 16-residue epitope)

NEVER prints raw amino acid sequences.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path("/root/autodl-tmp/changjiang")
AF_PARAMS = ROOT / "tools/BindCraft/params"
TARGET_PDB = ROOT / "data/target/3DI3_B_WT_I66.pdb"
IL7_EPITOPE_AUTH = {31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193}


def read_fasta(path: pathlib.Path) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    cur = None
    buf = []
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if cur is not None:
                items.append((cur, "".join(buf).upper()))
            cur = ln[1:].split()[0]
            buf = []
        else:
            buf.append(ln)
    if cur is not None:
        items.append((cur, "".join(buf).upper()))
    return items


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Superimpose P onto Q and return RMSD."""
    assert P.shape == Q.shape and P.shape[0] >= 3
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    P_rot = Pc @ R.T
    diff = P_rot - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def target_aligned_binder_rmsd(t1: np.ndarray, b1: np.ndarray, t2: np.ndarray, b2: np.ndarray) -> float:
    """Align t1 onto t2 via Kabsch, apply same transform to b1, compute RMSD vs b2."""
    assert t1.shape == t2.shape and b1.shape == b2.shape
    t1_mean = t1.mean(axis=0)
    t2_mean = t2.mean(axis=0)
    P = t1 - t1_mean
    Q = t2 - t2_mean
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    b1_aligned = (b1 - t1_mean) @ R.T + t2_mean
    diff = b1_aligned - b2
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def radius_of_gyration(coords: np.ndarray) -> float:
    c = coords - coords.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(c * c, axis=1))))


def parse_pdb_ca(pdb_path: pathlib.Path) -> Dict[str, List[Tuple[int, np.ndarray]]]:
    chains: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    seen = set()
    for ln in pdb_path.read_text().splitlines():
        if not ln.startswith("ATOM  "):
            continue
        atom_name = ln[12:16].strip()
        if atom_name != "CA":
            continue
        alt = ln[16]
        if alt not in (" ", "A"):
            continue
        ch = ln[21].strip() or "A"
        resseq = int(ln[22:26].strip())
        key = (ch, resseq)
        if key in seen:
            continue
        seen.add(key)
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        chains.setdefault(ch, []).append((resseq, xyz))
    return chains


def parse_esm_cif_ca(cif_path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    """Header-aware mmCIF parser for ESMFold2 complex CIF (chain A=219 target, chain B=binder)."""
    cols: List[str] = []
    chains: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    seen = set()
    in_atom = False
    for raw in cif_path.read_text(errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split(".", 1)[1].strip())
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            row = dict(zip(cols, toks))
            if row.get("group_PDB") != "ATOM":
                continue
            if row.get("label_atom_id", row.get("auth_atom_id")) != "CA":
                continue
            alt = row.get("label_alt_id", ".")
            if alt not in (".", "?", "A"):
                continue
            ch = row.get("auth_asym_id", row.get("label_asym_id", "A"))
            if ch in (".", "?"):
                ch = row.get("label_asym_id", "A")
            seq_id_str = row.get("label_seq_id", row.get("auth_seq_id", "0"))
            if seq_id_str in (".", "?"):
                seq_id_str = row.get("auth_seq_id", "0")
            resseq = int(seq_id_str)
            key = (ch, resseq)
            if key in seen:
                continue
            seen.add(key)
            xyz = np.array([float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])], dtype=np.float64)
            chains.setdefault(ch, []).append((resseq, xyz))
        elif in_atom and s.startswith("#"):
            in_atom = False
    # Target is chain A (219 aa), slice author 17..209 (0-based 16:209 = 193 CA) to match 3DI3_B_WT_I66
    t_list = chains.get("A", [])
    b_list = chains.get("B", [])
    t_ca = np.array([x[1] for x in t_list], dtype=np.float64)
    b_ca = np.array([x[1] for x in b_list], dtype=np.float64)
    return t_ca, b_ca


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--manifest_tsv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_recycles", type=int, default=3)
    ap.add_argument("--models", default="0,1", help="0-based AF2 ptm model indices (0,1 = model 1 & 2)")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    pdb_dir = out_dir / "pdbs"
    json_dir = out_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "af2ig_summary.csv"

    items = read_fasta(pathlib.Path(args.fasta))
    man = pd.read_csv(args.manifest_tsv, sep="\t")
    cif_map = dict(zip(man["design_id"].astype(str), man["v4_esm_cif"].fillna("").astype(str)))

    # Fallback ESMFold CIF lookup for any promoted outsiders
    esm_extra_dirs = [
        ROOT / "runs/portfolio_nov30/p1_esm_s0/esmfold2/structures",
        ROOT / "runs/esmfold2_r2step/esmfold2/structures",
        ROOT / "runs/esmfold2_surface26/esmfold2/structures",
    ]
    for did, _ in items:
        if not cif_map.get(did):
            for ed in esm_extra_dirs:
                cand = ed / f"{did}.cif"
                if cand.exists():
                    cif_map[did] = str(cand)
                    break

    # Load target PDB residue numbers (193 residues, author 17..209)
    target_pdb_chains = parse_pdb_ca(TARGET_PDB)
    target_resseqs = [r[0] for r in target_pdb_chains["B"]]
    target_len = len(target_resseqs)
    epitope_idx = [i for i, rs in enumerate(target_resseqs) if rs in IL7_EPITOPE_AUTH]
    print(f"[AF2-IG] Target {TARGET_PDB.name}: {target_len} CA, {len(epitope_idx)} IL-7 epitope residues")

    model_nums = [int(x) for x in args.models.split(",") if x.strip()]

    # Load already-done results
    done: Dict[str, dict] = {}
    for jf in json_dir.glob("*.json"):
        try:
            rec = json.loads(jf.read_text())
            if rec.get("status") == "ok" and rec.get("design_id"):
                done[rec["design_id"]] = rec
        except Exception:
            pass

    todo = [(did, seq) for did, seq in items if did not in done]
    print(f"[AF2-IG] Total={len(items)}, cached={len(done)}, todo={len(todo)}")

    if todo:
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
        from colabdesign import mk_afdesign_model, clear_mem

        # Group by binder length so JAX compiles once per unique length!
        by_len: Dict[int, List[Tuple[str, str]]] = {}
        for did, seq in todo:
            by_len.setdefault(len(seq), []).append((did, seq))

        for b_len in sorted(by_len.keys()):
            group = by_len[b_len]
            print(f"\n[AF2-IG] Compiling models for binder length={b_len} ({len(group)} designs)...", flush=True)
            clear_mem()
            cplx_model = mk_afdesign_model(
                protocol="binder",
                num_recycles=args.num_recycles,
                data_dir=str(AF_PARAMS),
                use_multimer=False,
                use_initial_guess=False,
                use_initial_atom_pos=False,
            )
            cplx_model.prep_inputs(
                pdb_filename=str(TARGET_PDB),
                chain="B",
                binder_len=b_len,
                rm_target_seq=False,
                rm_target_sc=False,
            )
            mono_model = mk_afdesign_model(
                protocol="hallucination",
                use_templates=False,
                initial_guess=False,
                use_initial_atom_pos=False,
                num_recycles=args.num_recycles,
                data_dir=str(AF_PARAMS),
                use_multimer=False,
            )
            mono_model.prep_inputs(length=b_len)

            for did, seq in group:
                t0 = time.time()
                try:
                    c_plddts, c_ptms, c_iptms, c_paes, c_ipaes, c_bplddts = [], [], [], [], [], []
                    c_ep_contacts, c_esm_brmsd, c_esm_trmsd, c_mono_rmsds = [], [], [], []
                    best_cplx_b_ca = None
                    best_cplx_iptm = -1.0

                    # Load ESMFold2 reference CA if available
                    esm_t_ca, esm_b_ca = None, None
                    cif_p = cif_map.get(did, "")
                    if cif_p and pathlib.Path(cif_p).exists():
                        et, eb = parse_esm_cif_ca(pathlib.Path(cif_p))
                        if len(et) == 219 and len(eb) == b_len:
                            esm_t_ca = et[16:209]  # 193 CA matching 3DI3_B_WT_I66
                            esm_b_ca = eb

                    # Predict complex across model_nums
                    cplx_binder_cas = []
                    for m_idx in model_nums:
                        cplx_model.predict(seq=seq, models=[m_idx], num_recycles=args.num_recycles, verbose=False)
                        log = cplx_model.aux["log"]
                        pdb_p = pdb_dir / f"{did}_cplx_m{m_idx+1}.pdb"
                        cplx_model.save_pdb(str(pdb_p))

                        plddt_all = np.asarray(cplx_model.aux["plddt"], dtype=np.float64)
                        b_plddt = float(plddt_all[-b_len:].mean())
                        c_plddts.append(float(log["plddt"]))
                        c_bplddts.append(b_plddt)
                        c_ptms.append(float(log["ptm"]))
                        c_iptms.append(float(log["i_ptm"]))
                        c_paes.append(float(log["pae"]) * 31.0)
                        c_ipaes.append(float(log["i_pae"]) * 31.0)

                        ch = parse_pdb_ca(pdb_p)
                        # ColabDesign saves target as A and binder as B
                        t_ca = np.array([x[1] for x in ch.get("A", [])], dtype=np.float64)
                        b_ca = np.array([x[1] for x in ch.get("B", [])], dtype=np.float64)
                        cplx_binder_cas.append(b_ca)
                        if float(log["i_ptm"]) > best_cplx_iptm and len(b_ca) == b_len:
                            best_cplx_iptm = float(log["i_ptm"])
                            best_cplx_b_ca = b_ca

                        if len(t_ca) == target_len and len(b_ca) == b_len:
                            # Count IL-7 epitope CA contacts within 10A
                            ep_coords = t_ca[epitope_idx]
                            dmat = np.linalg.norm(ep_coords[:, None, :] - b_ca[None, :, :], axis=-1)
                            c_ep_contacts.append(int((dmat.min(axis=1) <= 10.0).sum()))
                            if esm_t_ca is not None and esm_b_ca is not None:
                                c_esm_brmsd.append(kabsch_rmsd(b_ca, esm_b_ca))
                                c_esm_trmsd.append(target_aligned_binder_rmsd(t_ca, b_ca, esm_t_ca, esm_b_ca))

                    # Predict monomer alone
                    mono_model.set_seq(seq)
                    m_plddts, m_ptms, m_paes, m_rgs = [], [], [], []
                    for m_idx in model_nums:
                        mono_model.predict(models=[m_idx], num_recycles=args.num_recycles, verbose=False)
                        mlog = mono_model.aux["log"]
                        mpdb_p = pdb_dir / f"{did}_mono_m{m_idx+1}.pdb"
                        mono_model.save_pdb(str(mpdb_p))
                        m_plddts.append(float(mlog["plddt"]))
                        m_ptms.append(float(mlog["ptm"]))
                        m_paes.append(float(mlog["pae"]) * 31.0)
                        mch = parse_pdb_ca(mpdb_p)
                        m_ca = np.array([x[1] for x in mch.get("A", [])], dtype=np.float64)
                        if len(m_ca) == b_len:
                            m_rgs.append(radius_of_gyration(m_ca))
                            if best_cplx_b_ca is not None:
                                c_mono_rmsds.append(kabsch_rmsd(m_ca, best_cplx_b_ca))

                    rec = {
                        "design_id": did,
                        "length": b_len,
                        "status": "ok",
                        "elapsed_sec": round(time.time() - t0, 1),
                        "af2_cplx_plddt_mean": round(float(np.mean(c_plddts)), 4),
                        "af2_binder_plddt_mean": round(float(np.mean(c_bplddts)), 4),
                        "af2_binder_plddt_max": round(float(np.max(c_bplddts)), 4),
                        "af2_cplx_ptm_mean": round(float(np.mean(c_ptms)), 4),
                        "af2_cplx_iptm_mean": round(float(np.mean(c_iptms)), 4),
                        "af2_cplx_iptm_max": round(float(np.max(c_iptms)), 4),
                        "af2_cplx_pae_A_mean": round(float(np.mean(c_paes)), 3),
                        "af2_cplx_ipae_A_mean": round(float(np.mean(c_ipaes)), 3),
                        "af2_cplx_ipae_A_min": round(float(np.min(c_ipaes)), 3),
                        "af2_epitope_ca10A_mean": round(float(np.mean(c_ep_contacts)), 2) if c_ep_contacts else np.nan,
                        "af2_mono_plddt_mean": round(float(np.mean(m_plddts)), 4),
                        "af2_mono_ptm_mean": round(float(np.mean(m_ptms)), 4),
                        "af2_mono_pae_A_mean": round(float(np.mean(m_paes)), 3),
                        "af2_mono_rg_A": round(float(np.mean(m_rgs)), 3) if m_rgs else np.nan,
                        "af2_mono_vs_cplx_rmsd": round(float(np.mean(c_mono_rmsds)), 3) if c_mono_rmsds else np.nan,
                        "af2_vs_esm_binder_rmsd": round(float(np.mean(c_esm_brmsd)), 3) if c_esm_brmsd else np.nan,
                        "af2_vs_esm_target_aligned_rmsd": round(float(np.mean(c_esm_trmsd)), 3) if c_esm_trmsd else np.nan,
                    }
                    (json_dir / f"{did}.json").write_text(json.dumps(rec, indent=2))
                    done[did] = rec
                    print(
                        f"  [{len(done)}/{len(items)}] {did} (L{b_len}) | "
                        f"ipTM={rec['af2_cplx_iptm_mean']:.3f} ipAE={rec['af2_cplx_ipae_A_mean']:.2f}Å "
                        f"b_pLDDT={rec['af2_binder_plddt_mean']:.3f} mono_pTM={rec['af2_mono_ptm_mean']:.3f} "
                        f"m2c_RMSD={rec['af2_mono_vs_cplx_rmsd']}Å esm_tRMSD={rec['af2_vs_esm_target_aligned_rmsd']}Å "
                        f"({rec['elapsed_sec']}s)",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [ERR] {did}: {exc}", flush=True)
                    rec = {"design_id": did, "length": b_len, "status": f"error: {exc}"}
                    (json_dir / f"{did}.json").write_text(json.dumps(rec, indent=2))
                    done[did] = rec

                # Save incremental CSV after every design
                pd.DataFrame([done[d] for d, _ in items if d in done]).to_csv(out_csv, index=False)

    df_out = pd.DataFrame([done[d] for d, _ in items if d in done])
    df_out.to_csv(out_csv, index=False)
    print(f"\n[AF2-IG] DONE: {len(df_out)} rows written to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
